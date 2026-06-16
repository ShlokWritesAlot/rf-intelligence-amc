function net = build_model(cfg, phase)
% phase 1 : ResCNN only
% phase 2 : ResCNN + BiLSTM
% phase 3 : ResCNN + BiLSTM + Attention (burst data)
% phase 4 : ResCNN + BiLSTM + Attention (variable length)
% phase 5 : ResCNN + BiLSTM + Attention + sigmoid (overlap)
% phase 6 : ResCNN + BiLSTM + Attention + sigmoid (mega dataset)

    n_cls = cfg.num_classes;

    % ── Base layers ───────────────────────────────────────────────────
    inputLayer = sequenceInputLayer(2, 'Name', 'input', 'MinLength', 256);

    stemLayers = [
        convolution1dLayer(7, 32, 'Padding','same', 'Name','stem_conv')
        batchNormalizationLayer('Name','stem_bn')
        reluLayer('Name','stem_relu')
    ];

    rb1_main = [
        convolution1dLayer(3, 64, 'Padding','same', 'Name','rb1_c1')
        batchNormalizationLayer('Name','rb1_bn1')
        reluLayer('Name','rb1_r1')
        convolution1dLayer(3, 64, 'Padding','same', 'Name','rb1_c2')
        batchNormalizationLayer('Name','rb1_bn2')
    ];
    rb1_skip = convolution1dLayer(1, 64, 'Padding','same', 'Name','rb1_skip');
    rb1_add  = additionLayer(2, 'Name','rb1_add');
    rb1_out  = reluLayer('Name','rb1_out');

    rb2_main = [
        convolution1dLayer(3, 128, 'Padding','same', 'Name','rb2_c1')
        batchNormalizationLayer('Name','rb2_bn1')
        reluLayer('Name','rb2_r1')
        convolution1dLayer(3, 128, 'Padding','same', 'Name','rb2_c2')
        batchNormalizationLayer('Name','rb2_bn2')
    ];
    rb2_skip = convolution1dLayer(1, 128, 'Padding','same', 'Name','rb2_skip');
    rb2_add  = additionLayer(2, 'Name','rb2_add');
    rb2_out  = reluLayer('Name','rb2_out');

    rb3_main = [
        convolution1dLayer(3, 128, 'Padding','same', 'Name','rb3_c1')
        batchNormalizationLayer('Name','rb3_bn1')
        reluLayer('Name','rb3_r1')
        convolution1dLayer(3, 128, 'Padding','same', 'Name','rb3_c2')
        batchNormalizationLayer('Name','rb3_bn2')
    ];
    rb3_add = additionLayer(2, 'Name','rb3_add');
    rb3_out = reluLayer('Name','rb3_out');

    % ── Build layerGraph ──────────────────────────────────────────────
    lg = layerGraph();
    lg = addLayers(lg, inputLayer);
    lg = addLayers(lg, stemLayers);
    lg = addLayers(lg, rb1_main);
    lg = addLayers(lg, rb1_skip);
    lg = addLayers(lg, rb1_add);
    lg = addLayers(lg, rb1_out);
    lg = addLayers(lg, rb2_main);
    lg = addLayers(lg, rb2_skip);
    lg = addLayers(lg, rb2_add);
    lg = addLayers(lg, rb2_out);
    lg = addLayers(lg, rb3_main);
    lg = addLayers(lg, rb3_add);
    lg = addLayers(lg, rb3_out);

    % ── Wire connections ──────────────────────────────────────────────
    % Only non-sequential connections needed.
    % Sequential connections within each layer array are auto-made by addLayers.

    % Stem: only connect input → first stem layer
    lg = connectLayers(lg, 'input',     'stem_conv');

    % RB1
    lg = connectLayers(lg, 'stem_relu', 'rb1_c1');
    lg = connectLayers(lg, 'stem_relu', 'rb1_skip');
    lg = connectLayers(lg, 'rb1_bn2',   'rb1_add/in1');
    lg = connectLayers(lg, 'rb1_skip',  'rb1_add/in2');
    lg = connectLayers(lg, 'rb1_add',   'rb1_out');

    % RB2
    lg = connectLayers(lg, 'rb1_out',  'rb2_c1');
    lg = connectLayers(lg, 'rb1_out',  'rb2_skip');
    lg = connectLayers(lg, 'rb2_bn2',  'rb2_add/in1');
    lg = connectLayers(lg, 'rb2_skip', 'rb2_add/in2');
    lg = connectLayers(lg, 'rb2_add',  'rb2_out');

    % RB3
    lg = connectLayers(lg, 'rb2_out',  'rb3_c1');
    lg = connectLayers(lg, 'rb2_out',  'rb3_add/in2');
    lg = connectLayers(lg, 'rb3_bn2',  'rb3_add/in1');
    lg = connectLayers(lg, 'rb3_add',  'rb3_out');

    % ── Phase-specific tops ───────────────────────────────────────────

    if phase == 1
        top = [
            globalAveragePooling1dLayer('Name','gap')
            fullyConnectedLayer(128, 'Name','fc1')
            dropoutLayer(0.3, 'Name','drop1')
            fullyConnectedLayer(n_cls, 'Name','fc_out')
            softmaxLayer('Name','softmax')
            classificationLayer('Name','output','Classes',cfg.classes)
        ];
        lg = addLayers(lg, top);
        lg = connectLayers(lg, 'rb3_out', 'gap');
        net = lg;   % pass LayerGraph — trainNetwork initialises weights
        return;
    end

    if phase == 2
        top = [
            bilstmLayer(64, 'OutputMode','sequence', 'Name','bilstm')
            globalAveragePooling1dLayer('Name','gap')
            fullyConnectedLayer(128, 'Name','fc1')
            dropoutLayer(0.3, 'Name','drop1')
            fullyConnectedLayer(n_cls, 'Name','fc_out')
            softmaxLayer('Name','softmax')
            classificationLayer('Name','output','Classes',cfg.classes)
        ];
        lg = addLayers(lg, top);
        lg = connectLayers(lg, 'rb3_out', 'bilstm');
        net = lg;
        return;
    end

    if phase == 3 || phase == 4
        bilstm = bilstmLayer(64, 'OutputMode','sequence', 'Name','bilstm');
        lg = addLayers(lg, bilstm);
        lg = connectLayers(lg, 'rb3_out', 'bilstm');

        v = ver('Deep Learning Toolbox');
        has_attn = ~isempty(v) && str2double(v.Version) >= 14.3;

        if has_attn
            mid = [
                selfAttentionLayer(4, 32, 'Name','attn')
                globalAveragePooling1dLayer('Name','gap')
            ];
        else
            warning('build_model:no_attention', ...
                'selfAttentionLayer unavailable. Using GAP only.');
            mid = globalAveragePooling1dLayer('Name','gap');
        end
        lg = addLayers(lg, mid);
        lg = connectLayers(lg, 'bilstm', mid(1).Name);

        top = [
            fullyConnectedLayer(128, 'Name','fc1')
            dropoutLayer(0.3, 'Name','drop1')
            fullyConnectedLayer(n_cls, 'Name','fc_out')
            softmaxLayer('Name','softmax')
            classificationLayer('Name','output','Classes',cfg.classes)
        ];
        lg = addLayers(lg, top);
        lg = connectLayers(lg, 'gap', 'fc1');
        net = lg;
        return;
    end

    if phase == 5 || phase == 6
        bilstm = bilstmLayer(64, 'OutputMode','sequence', 'Name','bilstm');
        lg = addLayers(lg, bilstm);
        lg = connectLayers(lg, 'rb3_out', 'bilstm');

        v = ver('Deep Learning Toolbox');
        has_attn = ~isempty(v) && str2double(v.Version) >= 14.3;

        if has_attn
            mid = [
                selfAttentionLayer(4, 32, 'Name','attn')
                globalAveragePooling1dLayer('Name','gap')
            ];
        else
            mid = globalAveragePooling1dLayer('Name','gap');
        end
        lg = addLayers(lg, mid);
        lg = connectLayers(lg, 'bilstm', mid(1).Name);

        top = [
            fullyConnectedLayer(128, 'Name','fc1')
            dropoutLayer(0.3, 'Name','drop1')
            fullyConnectedLayer(n_cls, 'Name','fc_out')
        ];
        lg = addLayers(lg, top);
        lg = connectLayers(lg, 'gap', 'fc1');

        % dlnetwork for custom BCE training loop
        net = dlnetwork(lg, 'Initialize', false);
        return;
    end

    error('build_model: unknown phase %d. Valid: 1–6.', phase);

end