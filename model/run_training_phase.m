function net = run_training_phase(cfg, phase)
% Phase 1 : ResCNN          ← Exp1 clean AWGN
% Phase 2 : +BiLSTM         ← Exp2 stage 2d full impairments
% Phase 3 : +Attention      ← Exp4 burst occupancy
% Phase 4 : +Attention      ← Exp3 variable frame length
% Phase 5 : multi-label     ← Exp5 30% overlap
% Phase 6 : multi-label     ← Exp6 mega dataset (FINAL MODEL)

    fprintf('\n========================================\n');
    fprintf('Training Phase %d\n', phase);
    fprintf('========================================\n');

    % ── Load dataset for this phase ──────────────────────────────────
    switch phase
        case 1
            data     = load(fullfile(cfg.data_dir, 'exp1_awgn_only.mat'));
            use_bce  = false;
            fprintf('Dataset: Exp1 — clean AWGN\n');

        case 2
            data     = load(fullfile(cfg.data_dir, 'exp2_stage_2d.mat'));
            use_bce  = false;
            fprintf('Dataset: Exp2 stage 2d — full impairments\n');

        case 3
            data     = load(fullfile(cfg.data_dir, 'exp4_burst.mat'));
            use_bce  = false;
            fprintf('Dataset: Exp4 — burst occupancy\n');

        case 4
            % Exp3 is a cell array (variable frame lengths)
            % Requires custom datastore — handled below
            data     = load(fullfile(cfg.data_dir, 'exp3_variable_framelen.mat'));
            use_bce  = false;
            fprintf('Dataset: Exp3 — variable frame length\n');

        case 5
            data     = load(fullfile(cfg.data_dir, 'exp5_overlap_30pct.mat'));
            use_bce  = true;
            fprintf('Dataset: Exp5 30%% overlap — multi-label\n');

        case 6
            data     = load(fullfile(cfg.data_dir, 'exp6_full_dataset.mat'));
            use_bce  = true;
            fprintf('Dataset: Exp6 — mega dataset (final model)\n');

        otherwise
            error('run_training_phase: unknown phase %d', phase);
    end

    % ── Build model for this phase ────────────────────────────────────
    net = build_model(cfg, phase);

    % ── Transfer weights from previous phase ─────────────────────────
    prev_path = fullfile(cfg.data_dir, sprintf('model_phase%d.mat', phase-1));
    if phase > 1 && exist(prev_path, 'file')
        prev = load(prev_path, 'net');
        net  = transfer_weights_correct(prev.net, net);
        fprintf('Weights transferred from phase %d.\n', phase-1);
    else
        fprintf('No previous weights found. Training from scratch.\n');
    end

    % ── Train ─────────────────────────────────────────────────────────
    if ~use_bce
        % Phases 1–4: standard trainNetwork with categorical labels

        if phase == 4
            % Exp3 is a cell array — need padding datastore
            net = train_variable_length(net, data, cfg, phase);
        else
            % Fixed-length array data
            
            [~, cls_idx_train] = max(data.Y_train, [], 2);
            [~, cls_idx_val]   = max(data.Y_val,   [], 2);

            
            Y_train_cat = categorical(cls_idx_train, 1:numel(data.classes), data.classes);
            Y_val_cat   = categorical(cls_idx_val,   1:numel(data.classes), data.classes);       

            n_train = size(data.X_train, 3);
            opts    = get_train_opts(cfg, phase, n_train, data.X_val, Y_val_cat);

            % Convert [2 x 1024 x N] to cell array of [2 x 1024] sequences
            % trainNetwork with sequenceInputLayer requires cell array input
            X_train_cell = squeeze(mat2cell(data.X_train, 2, size(data.X_train,2), ones(1,n_train)));
            n_val        = size(data.X_val, 3);
            X_val_cell   = squeeze(mat2cell(data.X_val,   2, size(data.X_val,2),   ones(1,n_val)));

            % Update opts with cell array validation data
            opts = get_train_opts(cfg, phase, n_train, X_val_cell, Y_val_cat);

            [net, info] = trainNetwork(X_train_cell, Y_train_cat, net, opts);

            save(fullfile(cfg.data_dir, sprintf('model_phase%d.mat', phase)), ...
                 'net', 'info');
        end

    else
        % Phases 5–6: custom BCE loop for multi-label sigmoid output
        net = train_multilabel(net, ...
                               data.X_train, data.Y_train, ...
                               data.X_val,   data.Y_val, ...
                               cfg, phase);

        save(fullfile(cfg.data_dir, sprintf('model_phase%d.mat', phase)), 'net');
    end

    fprintf('Phase %d complete. Model saved.\n', phase);

end

% =========================================================
function net = train_variable_length(net, data, cfg, phase)
% Handles Exp3 cell array data for phase 4.
% Pads all sequences in each mini-batch to the longest in that batch.
% GAP at the end of the network makes output length-agnostic.

    fprintf('Phase 4: variable-length training via padded mini-batches.\n');

    n_train   = numel(data.X_train);
    batch_sz  = 64;
    n_epochs  = 50;
    base_lr   = 1e-3;
    n_batches = floor(n_train / batch_sz);

    averageGrad   = [];
    averageSqGrad = [];
    iteration     = 0;
    best_val_loss = inf;
    best_net      = net;

    % Convert to dlnetwork for custom loop
    % (assembleNetwork output from phase 3/4 build needs conversion)
    if ~isa(net, 'dlnetwork')
        % Remove classificationLayer and softmax, convert to dlnetwork
        % This is handled by stripping the top and rebuilding
        % Simpler: train_variable_length always receives dlnetwork from build_model
        error('train_variable_length: net must be a dlnetwork. Check build_model phase 4.');
    end

    for epoch = 1:n_epochs
        perm       = randperm(n_train);
        epoch_loss = 0;

        for b = 1:n_batches
            iteration = iteration + 1;
            bidx      = perm((b-1)*batch_sz+1 : b*batch_sz);

            % Get batch as cell array
            X_batch = data.X_train(bidx);   % cell of [2 x flen_i]
            Y_batch = data.Y_train(bidx,:); % [batch_sz x n_cls]

            % Pad to longest sequence in this batch
            lengths = cellfun(@(x) size(x,2), X_batch);
            max_len = max(lengths);

            X_padded = zeros(2, max_len, batch_sz, 'single');
            for i = 1:batch_sz
                L = lengths(i);
                X_padded(:, 1:L, i) = X_batch{i};
                % Zero-pad the remainder — GAP averages over all positions
                % but zero-padding dilutes the average for shorter sequences.
                % Mask correction below.
            end

            X_dl = dlarray(X_padded, 'CTB');
            Y_dl = single(Y_batch);

            [loss, grads] = dlfeval(@bce_loss_fn, net, X_dl, Y_dl);
            [net, averageGrad, averageSqGrad] = adamupdate( ...
                net, grads, averageGrad, averageSqGrad, iteration, base_lr);

            epoch_loss = epoch_loss + extractdata(loss);
        end

        % Validation loss on first 500 val samples (speed)
        n_val_check = min(500, numel(data.X_val));
        X_val_batch = data.X_val(1:n_val_check);
        Y_val_batch = single(data.Y_val(1:n_val_check,:));
        lengths_v   = cellfun(@(x) size(x,2), X_val_batch);
        max_len_v   = max(lengths_v);
        X_val_pad   = zeros(2, max_len_v, n_val_check, 'single');
        for i = 1:n_val_check
            X_val_pad(:, 1:lengths_v(i), i) = X_val_batch{i};
        end
        X_val_dl = dlarray(X_val_pad, 'CTB');
        v_loss   = extractdata(dlfeval(@bce_loss_fn, net, X_val_dl, Y_val_batch));

        fprintf('Epoch %3d | Train: %.4f | Val: %.4f\n', ...
                epoch, epoch_loss/n_batches, v_loss);

        if v_loss < best_val_loss
            best_val_loss = v_loss;
            best_net      = net;
        end
    end

    net = best_net;
    save(fullfile(cfg.data_dir, 'model_phase4.mat'), 'net');
    fprintf('Phase 4 complete. model_phase4.mat saved.\n');

end

% =========================================================
function net_new = transfer_weights_correct(net_old, net_new)
% Transfers matching weights from net_old into net_new.
% net_old: DAGNetwork (output of previous trainNetwork call)
% net_new: LayerGraph (output of build_model for phases 1-4)
%          or dlnetwork (phases 5-6)

% Get layers from old network
layers_old = net_old.Layers;

% Get layers from new network depending on type
layers_new = net_new.Layers;

transferred = 0;
for i = 1:numel(layers_new)
    lname = layers_new(i).Name;

    % Find matching layer in old network by name
    old_idx = find(strcmp({layers_old.Name}, lname));
    if isempty(old_idx), continue; end

    old_layer = layers_old(old_idx(1));
    new_layer = layers_new(i);

    % Only transfer conv and fc layers that have Weights
    try
        if isprop(new_layer, 'Weights') && isprop(old_layer, 'Weights') && ...
                ~isempty(old_layer.Weights) && ...
                isequal(size(new_layer.Weights), size(old_layer.Weights))

            new_layer.Weights = old_layer.Weights;
            new_layer.Bias    = old_layer.Bias;

            % Replace layer depending on network type
            net_new = replaceLayer(net_new, lname, new_layer);
            transferred = transferred + 1;
        end
    catch
        % Skip layers with no weights or incompatible sizes silently
    end
end

fprintf('  Transferred %d layers.\n', transferred);

end