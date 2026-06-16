function generate_dataset_exp4(cfg)

rng(42);

occupancy_vals = [0.2, 0.4, 0.6, 0.8, 1.0];
n_occ  = numel(occupancy_vals);
n_snr  = numel(cfg.snr_vals);
n_cls  = cfg.num_classes;
spc    = cfg.samples_per_class;
total  = n_cls * n_snr * n_occ * spc;

% Memory estimate
mem_GB = total * 2 * cfg.frame_len * 4 / 1e9;
fprintf('Exp4: %d samples, estimated memory: %.2f GB\n', total, mem_GB);
if mem_GB > 4.0
    warning('generate_dataset_exp4:memory', ...
        '%.1f GB required. Consider reducing samples_per_class for Exp4.', mem_GB);
end

X       = zeros(2, cfg.frame_len, total, 'single');
Y       = zeros(total, n_cls,            'single');
SNR_log = zeros(total, 1,                'single');
OCC_log = zeros(total, 1,                'single');

idx = 1;
for c = 1:n_cls
    cls = cfg.classes{c};
    fprintf('Exp4 | Class: %s\n', cls);

    for s = 1:n_snr
        snr = cfg.snr_vals(s);
        for o = 1:n_occ
            occ = occupancy_vals(o);
            for k = 1:spc
                iq = generate_single_iq(cls, cfg);
                iq = apply_impairments(iq, cfg, 'full');
                r  = insert_burst(iq, snr, occ);

                X(1,:,idx)   = single(real(r));
                X(2,:,idx)   = single(imag(r));
                Y(idx,c)     = 1;
                SNR_log(idx) = snr;
                OCC_log(idx) = occ;
                idx = idx + 1;
            end
        end
    end
end

perm    = randperm(total);
X       = X(:,:,perm);
Y       = Y(perm,:);
SNR_log = SNR_log(perm);
OCC_log = OCC_log(perm);

n_train = floor(cfg.train_ratio * total);
n_val   = floor(cfg.val_ratio   * total);

splits.X_train    = X(:,:,1:n_train);
splits.Y_train    = Y(1:n_train,:);
splits.X_val      = X(:,:,n_train+1:n_train+n_val);
splits.Y_val      = Y(n_train+1:n_train+n_val,:);
splits.X_test     = X(:,:,n_train+n_val+1:end);
splits.Y_test     = Y(n_train+n_val+1:end,:);
splits.SNR_test   = SNR_log(n_train+n_val+1:end);
splits.OCC_test   = OCC_log(n_train+n_val+1:end);
splits.classes    = cfg.classes;
splits.snr_vals   = cfg.snr_vals;
splits.cfg        = cfg;

fname = fullfile(cfg.data_dir, 'exp4_burst.mat');
save(fname, '-struct', 'splits', '-v7.3');
fprintf('Saved %d samples → %s\n', total, fname);

end