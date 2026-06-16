function sanity_check_exp2(cfg, stage)

fname = fullfile(cfg.data_dir, sprintf('exp2_stage_%s.mat', stage));
data  = load(fname);

[~, cls_idx] = max(data.Y_test, [], 2);
snr_target   = 15;
snr_tol      = 1;

figure('Name', sprintf('Stage %s — Constellations at 15dB', stage));
for c = 1:cfg.num_classes
    mask     = (cls_idx == c) & (abs(data.SNR_test - snr_target) < snr_tol);
    idx_list = find(mask);
    if isempty(idx_list), continue; end

    k  = idx_list(1);
    iq = squeeze(data.X_test(1,:,k)) + 1j*squeeze(data.X_test(2,:,k));

    subplot(2, 5, c);
    plot(real(iq(1:300)), imag(iq(1:300)), '.', ...
        'MarkerSize', 2, 'Color', [0.8 0.3 0.2]);
    title(cfg.classes{c}, 'FontSize', 9);
    axis equal; grid on;
    xlabel('I'); ylabel('Q');
end
sgtitle(sprintf('Stage %s — constellations should be smeared', stage));

% CFO effect on QPSK
if ismember(stage, {'2a','2b','2c','2d','full'})
    qi   = find(strcmp(cfg.classes, 'QPSK'));
    mask = (cls_idx == qi) & (abs(data.SNR_test - 20) < snr_tol);
    k    = find(mask, 1);
    if ~isempty(k)
        iq = squeeze(data.X_test(1,:,k)) + 1j*squeeze(data.X_test(2,:,k));
        figure('Name','CFO effect on QPSK');
        plot(real(iq), imag(iq), '.', 'MarkerSize', 2);
        title(sprintf('QPSK with CFO (stage %s) — should see ring, not 4 clusters', stage));
        axis equal; grid on;
    end
end

end