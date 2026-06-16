function generate_dataset_exp5(cfg, overlap_ratio)

rng(42);

% Overlap pairs: class_a is drawn from the outer class loop,
% class_b is drawn from this table (the "interferer" class).
% This gives n_cls different class_a values paired with n_pairs class_b options.
overlap_pairs_b = {'GFSK'; 'FM'; 'QPSK'; 'GFSK'; 'BPSK'; 'OFDM'; 'SSB-AM'};

n_snr    = numel(cfg.snr_vals);
n_cls    = cfg.num_classes;
spc      = cfg.samples_per_class;
n_single = n_cls * n_snr * spc;
n_overlap = floor(n_single * overlap_ratio / (1 - overlap_ratio));
total     = n_single + n_overlap;

X       = zeros(2, cfg.frame_len, total, 'single');
Y       = zeros(total, n_cls,            'single');
SNR_log = zeros(total, 1,                'single');

% --- Single-signal samples ---
idx = 1;
for c = 1:n_cls
    cls = cfg.classes{c};
    for s = 1:n_snr
        snr = cfg.snr_vals(s);
        for k = 1:spc
            iq = generate_single_iq(cls, cfg);
            iq = apply_impairments(iq, cfg, 'full');
            r  = add_awgn(iq, snr);
            X(1,:,idx)   = single(real(r));
            X(2,:,idx)   = single(imag(r));
            Y(idx,c)     = 1;
            SNR_log(idx) = snr;
            idx = idx + 1;
        end
    end
end

% --- Overlapping samples ---
n_pairs = numel(overlap_pairs_b);
for i = 1:n_overlap
    cls_a    = cfg.classes{randi(n_cls)};   % random class A
    cls_b    = overlap_pairs_b{mod(i-1, n_pairs)+1};
    snr      = cfg.snr_vals(randi(n_snr));

    [r, label]   = gen_overlap_pair(cfg, cls_a, cls_b, snr);
    X(1,:,idx)   = single(real(r));
    X(2,:,idx)   = single(imag(r));
    Y(idx,:)     = label;
    SNR_log(idx) = snr;
    idx = idx + 1;
end

perm    = randperm(total);
X       = X(:,:,perm);
Y       = Y(perm,:);
SNR_log = SNR_log(perm);

n_train = floor(cfg.train_ratio * total);
n_val   = floor(cfg.val_ratio   * total);

splits.X_train       = X(:,:,1:n_train);
splits.Y_train       = Y(1:n_train,:);
splits.X_val         = X(:,:,n_train+1:n_train+n_val);
splits.Y_val         = Y(n_train+1:n_train+n_val,:);
splits.X_test        = X(:,:,n_train+n_val+1:end);
splits.Y_test        = Y(n_train+n_val+1:end,:);
splits.SNR_test      = SNR_log(n_train+n_val+1:end);
splits.classes       = cfg.classes;
splits.overlap_ratio = overlap_ratio;
splits.cfg           = cfg;

fname = fullfile(cfg.data_dir, ...
    sprintf('exp5_overlap_%.0fpct.mat', overlap_ratio*100));
save(fname, '-struct', 'splits', '-v7.3');
fprintf('Saved %d samples (%.0f%% overlap) → %s\n', ...
    total, overlap_ratio*100, fname);

end