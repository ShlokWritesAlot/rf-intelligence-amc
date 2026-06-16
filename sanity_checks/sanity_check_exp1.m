function sanity_check_exp1(cfg)

data = load(fullfile(cfg.data_dir, 'exp1_awgn_only.mat'));

% X format is now [2 x frame_len x N]
n_train = size(data.X_train, 3);
n_val   = size(data.X_val,   3);
n_test  = size(data.X_test,  3);

fprintf('=== Dataset Summary ===\n');
fprintf('Train:  %d samples\n', n_train);
fprintf('Val:    %d samples\n', n_val);
fprintf('Test:   %d samples\n', n_test);

% Class distribution in training set
[~, cls_idx_train] = max(data.Y_train, [], 2);
fprintf('\nClass distribution (train):\n');
for c = 1:cfg.num_classes
    n = sum(cls_idx_train == c);
    fprintf('  %-8s : %d\n', cfg.classes{c}, n);
end

% Power check
% After AWGN: E[|r|^2] = signal_power + noise_power = 1 + 1/snr_linear
% At high SNR (~20dB): expect ~1.01. At low SNR (-20dB): expect ~101.
fprintf('\nPower check (first 5 test samples):\n');
[~, cls_idx_test] = max(data.Y_test, [], 2);
for k = 1:5
    iq  = squeeze(data.X_test(1,:,k)) + 1j*squeeze(data.X_test(2,:,k));
    pwr = mean(abs(iq).^2);
    snr_k = data.SNR_test(k);
    expected = 1 + 10^(-snr_k/10);
    fprintf('  Sample %d  SNR=%3.0fdB  power=%.4f  expected≈%.4f\n', ...
        k, snr_k, pwr, expected);
end

% IQ scatter per class at SNR=10dB
snr_target = 10;
snr_tol    = 1;

figure('Name','IQ Samples per Class at 10dB SNR');
for c = 1:cfg.num_classes
    mask     = (cls_idx_test == c) & (abs(data.SNR_test - snr_target) < snr_tol);
    idx_list = find(mask);
    if isempty(idx_list)
        warning('sanity_check_exp1: no test samples for class %s at SNR=10dB', ...
            cfg.classes{c});
        continue;
    end

    k  = idx_list(1);
    iq = squeeze(data.X_test(1,:,k)) + 1j*squeeze(data.X_test(2,:,k));

    subplot(2, 5, c);
    plot(real(iq(1:200)), imag(iq(1:200)), '.', ...
        'MarkerSize', 3, 'Color', [0.2 0.4 0.8]);
    title(cfg.classes{c}, 'FontSize', 9);
    axis equal; grid on;
    xlabel('I'); ylabel('Q');
end
sgtitle('Constellation / IQ scatter — 10 dB SNR');

% Amplitude envelope: FM vs OFDM at SNR=20dB
figure('Name','Amplitude envelope comparison');
mod_pair = {'FM','OFDM'};
for p = 1:2
    [~, ci] = ismember(mod_pair{p}, cfg.classes);
    mask     = (cls_idx_test == ci) & (abs(data.SNR_test - 20) < snr_tol);
    idx_list = find(mask);
    if isempty(idx_list), continue; end

    k  = idx_list(1);
    iq = squeeze(data.X_test(1,:,k)) + 1j*squeeze(data.X_test(2,:,k));

    subplot(1, 2, p);
    plot(abs(iq));
    title(sprintf('%s amplitude envelope', mod_pair{p}));
    xlabel('Sample'); ylabel('|IQ|');
    ylim([0 3]); grid on;
end

end