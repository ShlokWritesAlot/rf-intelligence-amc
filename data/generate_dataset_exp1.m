function generate_dataset_exp1(cfg)

rng(42);

n_snr = numel(cfg.snr_vals);
n_cls = cfg.num_classes;
spc   = cfg.samples_per_class;
total = n_cls * n_snr * spc;

% Store as [2 x frame_len x N] — channel-first, matching dlarray 'CBT' format.
% Avoids permutation at training time.
X       = zeros(2, cfg.frame_len, total, 'single');
Y       = zeros(total, n_cls,            'single');
SNR_log = zeros(total, 1,                'single');

idx = 1;
for c = 1:n_cls
    cls = cfg.classes{c};
    fprintf('Generating: %s\n', cls);

    for s = 1:n_snr
        snr = cfg.snr_vals(s);

        for k = 1:spc
            iq = generate_single_iq(cls, cfg);
            r  = add_awgn(iq, snr);

            % Store channel-first: row 1 = I, row 2 = Q
            X(1, :, idx) = single(real(r));
            X(2, :, idx) = single(imag(r));

            Y(idx, c)    = 1;
            SNR_log(idx) = snr;
            idx = idx + 1;
        end
    end
end

% Shuffle
perm    = randperm(total);
X       = X(:, :, perm);
Y       = Y(perm, :);
SNR_log = SNR_log(perm);

% Split
n_train = floor(cfg.train_ratio * total);
n_val   = floor(cfg.val_ratio   * total);
n_test  = total - n_train - n_val;

splits.X_train   = X(:, :, 1:n_train);
splits.Y_train   = Y(1:n_train, :);
splits.X_val     = X(:, :, n_train+1 : n_train+n_val);
splits.Y_val     = Y(n_train+1 : n_train+n_val, :);
splits.X_test    = X(:, :, n_train+n_val+1 : end);
splits.Y_test    = Y(n_train+n_val+1 : end, :);
splits.SNR_test  = SNR_log(n_train+n_val+1 : end);
splits.classes   = cfg.classes;
splits.snr_vals  = cfg.snr_vals;
splits.frame_len = cfg.frame_len;
splits.cfg       = cfg;    % save full config for reproducibility

fprintf('Split: train=%d  val=%d  test=%d\n', n_train, n_val, n_test);

save_path = fullfile(cfg.data_dir, 'exp1_awgn_only.mat');
save(save_path, '-struct', 'splits', '-v7.3');
fprintf('Saved %d samples → %s\n', total, save_path);

end