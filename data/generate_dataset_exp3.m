function generate_dataset_exp3(cfg)

rng(42);

flen_options = cfg.frame_lengths;
n_flen = numel(flen_options);
n_snr  = numel(cfg.snr_vals);
n_cls  = cfg.num_classes;
spc    = cfg.samples_per_class;
total  = n_cls * n_snr * n_flen * spc;

X_all   = cell(total, 1);
Y_all   = zeros(total, n_cls, 'single');
SNR_all = zeros(total, 1,     'single');
FL_all  = zeros(total, 1,     'single');

idx = 1;
for c = 1:n_cls
    cls = cfg.classes{c};
    for s = 1:n_snr
        snr = cfg.snr_vals(s);
        for f = 1:n_flen
            cfg_f          = cfg;
            cfg_f.frame_len = flen_options(f);

            for k = 1:spc
                iq = generate_single_iq(cls, cfg_f);
                iq = apply_impairments(iq, cfg_f, 'full');
                r  = add_awgn(iq, snr);

                % Store as [2 x flen] — channel-first, variable second dim
                X_all{idx}   = single([real(r); imag(r)]);
                Y_all(idx,c) = 1;
                SNR_all(idx) = snr;
                FL_all(idx)  = flen_options(f);
                idx = idx + 1;
            end
        end
    end
end

% Trim in case of early exit (should be exactly total)
total_actual = idx - 1;
X_all   = X_all(1:total_actual);
Y_all   = Y_all(1:total_actual,:);
SNR_all = SNR_all(1:total_actual);
FL_all  = FL_all(1:total_actual);

perm    = randperm(total_actual);
X_all   = X_all(perm);
Y_all   = Y_all(perm,:);
SNR_all = SNR_all(perm);
FL_all  = FL_all(perm);

n_train = floor(cfg.train_ratio * total_actual);
n_val   = floor(cfg.val_ratio   * total_actual);

splits.X_train   = X_all(1:n_train);
splits.Y_train   = Y_all(1:n_train,:);
splits.X_val     = X_all(n_train+1:n_train+n_val);
splits.Y_val     = Y_all(n_train+1:n_train+n_val,:);
splits.X_test    = X_all(n_train+n_val+1:end);
splits.Y_test    = Y_all(n_train+n_val+1:end,:);
splits.SNR_test  = SNR_all(n_train+n_val+1:end);
splits.FL_test   = FL_all(n_train+n_val+1:end);   % FIX: was missing
splits.classes   = cfg.classes;
splits.cfg       = cfg;

fname = fullfile(cfg.data_dir, 'exp3_variable_framelen.mat');
save(fname, '-struct', 'splits', '-v7.3');
fprintf('Saved %d samples → %s\n', total_actual, fname);

% Training note: variable-length inputs require a custom mini-batch datastore
% that pads shorter sequences to the longest in each batch, or a network
% using GlobalAveragePooling1d (frame-length agnostic). Standard trainNetwork
% with array input will fail on this cell array data.

end