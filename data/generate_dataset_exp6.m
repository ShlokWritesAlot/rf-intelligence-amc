function generate_dataset_exp6(cfg)

    rng(42);

    cfg.samples_per_class = 500;

    n_cls = cfg.num_classes;
    n_snr = numel(cfg.snr_vals);
    spc   = cfg.samples_per_class;
    total = n_cls * n_snr * spc;

    occupancy_vals  = [0.2, 0.4, 0.6, 0.8, 1.0];
    interferer_pool = {'GFSK','FM','QPSK','BPSK','OFDM','DSB-AM','SSB-AM'};

    % Composition probabilities (must sum to 1.0)
    % Use a single rand() per sample with cumulative thresholds.
    p_clean    = 0.20;
    p_impaired = 0.40;   % cumulative: 0.60
    p_burst    = 0.20;   % cumulative: 0.80
    p_overlap  = 0.20;   % cumulative: 1.00
    thresh = cumsum([p_clean, p_impaired, p_burst, p_overlap]);

    X        = zeros(2, cfg.frame_len, total, 'single');
    Y        = zeros(total, n_cls,            'single');
    SNR_log  = zeros(total, 1,                'single');
    TYPE_log = zeros(total, 1,                'uint8');

    idx = 1;
    for c = 1:n_cls
        cls = cfg.classes{c};
        fprintf('Exp6 | %s\n', cls);

        for s = 1:n_snr
            snr = cfg.snr_vals(s);
            for k = 1:spc

                % Single draw determines sample type
                u = rand();

                if u < thresh(1)
                    % --- Clean AWGN ---
                    iq  = generate_single_iq(cls, cfg);
                    r   = add_awgn(iq, snr);
                    lbl = zeros(1,n_cls); lbl(c) = 1;
                    t   = 1;

                elseif u < thresh(2)
                    % --- Full impairments ---
                    iq  = generate_single_iq(cls, cfg);
                    iq  = apply_impairments(iq, cfg, 'full');
                    r   = add_awgn(iq, snr);
                    lbl = zeros(1,n_cls); lbl(c) = 1;
                    t   = 2;

                elseif u < thresh(3)
                    % --- Burst occupancy ---
                    occ = occupancy_vals(randi(numel(occupancy_vals)));
                    iq  = generate_single_iq(cls, cfg);
                    iq  = apply_impairments(iq, cfg, 'full');
                    r   = insert_burst(iq, snr, occ);
                    lbl = zeros(1,n_cls); lbl(c) = 1;
                    t   = 3;

                else
                    % --- Overlapping signals ---
                    cls_b    = interferer_pool{randi(numel(interferer_pool))};
                    [r, lbl] = gen_overlap_pair(cfg, cls, cls_b, snr);
                    t = 4;
                end

                X(1,:,idx)    = single(real(r));
                X(2,:,idx)    = single(imag(r));
                Y(idx,:)      = lbl;
                SNR_log(idx)  = snr;
                TYPE_log(idx) = t;
                idx = idx + 1;
            end
        end
    end

    % total is exact (no pre-allocation surplus)
    perm     = randperm(total);
    X        = X(:,:,perm);
    Y        = Y(perm,:);
    SNR_log  = SNR_log(perm);
    TYPE_log = TYPE_log(perm);

    n_train = floor(cfg.train_ratio * total);
    n_val   = floor(cfg.val_ratio   * total);

    splits.X_train    = X(:,:,1:n_train);
    splits.Y_train    = Y(1:n_train,:);
    splits.X_val      = X(:,:,n_train+1:n_train+n_val);
    splits.Y_val      = Y(n_train+1:n_train+n_val,:);
    splits.X_test     = X(:,:,n_train+n_val+1:end);
    splits.Y_test     = Y(n_train+n_val+1:end,:);
    splits.SNR_test   = SNR_log(n_train+n_val+1:end);
    splits.TYPE_test  = TYPE_log(n_train+n_val+1:end);
    splits.classes    = cfg.classes;
    splits.snr_vals   = cfg.snr_vals;
    splits.cfg        = cfg;

    fname = fullfile(cfg.data_dir, 'exp6_full_dataset.mat');
    save(fname, '-struct', 'splits', '-v7.3');
    fprintf('Saved %d total samples → %s\n', total, fname);

end