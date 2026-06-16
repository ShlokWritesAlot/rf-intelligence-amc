function sanity_check_exp4(cfg)

data = load(fullfile(cfg.data_dir, 'exp4_burst.mat'));

figure('Name','Burst occupancy — amplitude envelopes');
occs = [0.2, 0.6, 1.0];
for p = 1:3
    occ      = occs(p);
    mask     = abs(data.OCC_test - occ) < 0.01;
    k        = find(mask, 1);
    if isempty(k)
        warning('No test samples with occupancy=%.1f', occ);
        continue;
    end
    iq = squeeze(data.X_test(1,:,k)) + 1j*squeeze(data.X_test(2,:,k));

    subplot(1, 3, p);
    plot(abs(iq));
    title(sprintf('Occupancy = %.0f%%', occ*100));
    xlabel('Sample'); ylabel('|IQ|');
    ylim([0 3]); grid on;
end
sgtitle('Burst should be visible as elevated amplitude within noise floor');

end