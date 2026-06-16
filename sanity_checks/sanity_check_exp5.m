function sanity_check_exp5(cfg, overlap_ratio)

fname = fullfile(cfg.data_dir, ...
    sprintf('exp5_overlap_%.0fpct.mat', overlap_ratio*100));
data  = load(fname);

label_counts = sum(data.Y_test, 2);
n_single = sum(label_counts == 1);
n_multi  = sum(label_counts >= 2);
fprintf('Test set — single label: %d  multi-label: %d\n', n_single, n_multi);
fprintf('Actual overlap fraction: %.3f (target: %.2f)\n', ...
    n_multi/(n_single+n_multi), overlap_ratio);

% Show one overlapping sample
mask = label_counts >= 2;
k    = find(mask, 1);
if isempty(k)
    warning('No multi-label samples in test set.'); return;
end

iq = squeeze(data.X_test(1,:,k)) + 1j*squeeze(data.X_test(2,:,k));
active_classes = cfg.classes(logical(data.Y_test(k,:)));
title_str = strjoin(active_classes, ' + ');

figure;
subplot(1,2,1);
plot(real(iq(1:300)), imag(iq(1:300)), '.', 'MarkerSize',2);
title(sprintf('IQ scatter: %s', title_str));
axis equal; grid on;

subplot(1,2,2);
pwelch(iq, [], [], [], 'centered');
title(sprintf('PSD: %s', title_str));

end