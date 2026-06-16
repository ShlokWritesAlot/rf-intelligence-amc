function run_exp8(cfg)
% Experiment 8 — Open-Set Recognition via Mahalanobis Distance
%
% Loads the final model (model_phase6.mat), fits per-class Mahalanobis
% statistics on L2-normalised training features, calibrates a rejection
% threshold at 5% FPR using pi/4-DQPSK as the unknown class, then
% evaluates on the test set.
%
% Standalone helper files required (no local functions in this file):
%   extract_features.m
%   fit_mahalanobis.m
%   predict_with_ood.m
%   calibrate_threshold.m
%
% Outputs:
%   mahalanobis_stats.mat   — class means and inverse covariance
%   exp8_ood_results.mat    — threshold, accuracy, UDR

    % ── Load final model ──────────────────────────────────────────────
    model_path = fullfile(cfg.data_dir, 'model_phase6.mat');
    if ~exist(model_path, 'file')
        error('run_exp8: model_phase6.mat not found. Run training phases first.');
    end
    m   = load(model_path, 'net');
    net = m.net;

    % ── Load mega dataset ─────────────────────────────────────────────
    data_path = fullfile(cfg.data_dir, 'exp6_full_dataset.mat');
    if ~exist(data_path, 'file')
        error('run_exp8: exp6_full_dataset.mat not found.');
    end
    data = load(data_path);

    fprintf('Model and dataset loaded.\n');
    fprintf('Test set: %d samples, %d classes\n', ...
            size(data.X_test, 3), cfg.num_classes);

    % ── Step 1: Extract training features ────────────────────────────
    fprintf('\nStep 1: Extracting training features...\n');
    feats_train_raw = extract_features(net, data.X_train);

    % L2 normalise before fitting Mahalanobis statistics
    feats_train = feats_train_raw ./ (sqrt(sum(feats_train_raw.^2, 2)) + 1e-8);

    % ── Step 2: Fit Mahalanobis statistics ───────────────────────────
    fprintf('Step 2: Fitting Mahalanobis statistics...\n');
    maha = fit_mahalanobis(feats_train, data.Y_train, cfg);
    save(fullfile(cfg.data_dir, 'mahalanobis_stats.mat'), 'maha');
    fprintf('Mahalanobis stats saved.\n');

    % ── Step 3: Generate unknown class (pi/4-DQPSK) ──────────────────
    % pi/4-DQPSK is NOT in the 11-class training set.
    % SSB-AM cannot be used as unknown — it is now a training class.
    fprintf('\nStep 3: Generating unknown class (pi/4-DQPSK)...\n');

    n_unknown = 1000;
    X_unknown = zeros(2, cfg.frame_len, n_unknown, 'single');

    for k = 1:n_unknown
        % pi/4-DQPSK: differential phase increments from {+pi/4, +3pi/4, -pi/4, -3pi/4}
        n_sym   = ceil(cfg.frame_len / cfg.sps) + cfg.rrc_span;
        deltas  = [pi/4, 3*pi/4, -pi/4, -3*pi/4];
        inc     = deltas(randi(4, 1, n_sym));
        phase   = cumsum(inc);
        symbols = exp(1j * phase);

        % Upsample
        upsampled                = zeros(1, n_sym * cfg.sps);
        upsampled(1:cfg.sps:end) = symbols;

        % RRC pulse shaping
        h_rrc = make_rrc_filter(cfg);
        sig   = conv(upsampled, h_rrc, 'same');

        % Trim transient
        trim_start = floor(cfg.rrc_span * cfg.sps / 2) + 1;
        trim_end   = trim_start + cfg.frame_len - 1;
        iq         = sig(trim_start : trim_end);
        iq         = iq / sqrt(mean(abs(iq).^2));

        % Full impairment stack and AWGN at SNR = 10 dB
        iq = apply_impairments(iq, cfg, 'full');
        r  = add_awgn(iq, 10);

        X_unknown(1,:,k) = single(real(r));
        X_unknown(2,:,k) = single(imag(r));
    end
    fprintf('Generated %d unknown (pi/4-DQPSK) samples.\n', n_unknown);

    % ── Step 4: Calibrate rejection threshold ────────────────────────
    fprintf('\nStep 4: Calibrating rejection threshold (target FPR = 5%%)...\n');
    threshold = calibrate_threshold(net, maha, ...
                                    data.X_val, data.Y_val, ...
                                    X_unknown, 0.05);
    fprintf('Threshold: %.4f\n', threshold);

    % ── Step 5: Evaluate on known test set ───────────────────────────
    fprintf('\nStep 5: Evaluating on known test set...\n');
    [pred_cls, is_unk, d_min_known] = predict_with_ood(net, data.X_test, ...
                                                        maha, threshold);
    [~, true_cls] = max(data.Y_test, [], 2);

    % Accuracy only on samples not rejected as unknown
    known_mask = ~is_unk;
    if sum(known_mask) > 0
        acc_known = mean(pred_cls(known_mask) == true_cls(known_mask));
    else
        acc_known = 0;
        warning('run_exp8: all test samples rejected as unknown. Threshold too low.');
    end

    % False rejection rate: known samples incorrectly flagged as unknown
    false_rejection_rate = mean(is_unk);

    % ── Step 6: Evaluate unknown detection rate ───────────────────────
    fprintf('Step 6: Evaluating unknown detection rate...\n');
    [~, is_unk_unknown, d_min_unknown] = predict_with_ood(net, X_unknown, ...
                                                           maha, threshold);
    udr = mean(is_unk_unknown);

    % ── Step 7: Print results ─────────────────────────────────────────
    fprintf('\n=== Experiment 8 Results ===\n');
    fprintf('Threshold:                        %.4f\n', threshold);
    fprintf('Known class accuracy (filtered):  %.2f%%\n', acc_known*100);
    fprintf('Unknown Detection Rate (UDR):     %.2f%%\n', udr*100);
    fprintf('Known samples rejected (FRR):     %.2f%%\n', false_rejection_rate*100);

    fprintf('\nPer-class rejection rate:\n');
    fprintf('%-12s  %8s  %8s\n', 'Class', 'Total', 'Rejected%');
    fprintf('%s\n', repmat('-', 1, 32));
    for c = 1:cfg.num_classes
        cls_mask     = true_cls == c;
        n_cls_c      = sum(cls_mask);
        n_rejected   = sum(is_unk(cls_mask));
        pct_rejected = 100 * n_rejected / max(n_cls_c, 1);
        fprintf('%-12s  %8d  %7.1f%%\n', cfg.classes{c}, n_cls_c, pct_rejected);
    end

    % ── Step 8: Distance distribution plot ───────────────────────────
    figure('Name', 'Mahalanobis Distance Distributions');

    histogram(d_min_known(known_mask), 50, ...
              'FaceColor', [0.2 0.4 0.8], ...
              'FaceAlpha', 0.6, ...
              'DisplayName', 'Known (accepted)');
    hold on;

    if sum(~known_mask) > 0
        histogram(d_min_known(~known_mask), 50, ...
                  'FaceColor', [0.9 0.6 0.1], ...
                  'FaceAlpha', 0.6, ...
                  'DisplayName', 'Known (rejected)');
    end

    histogram(d_min_unknown, 50, ...
              'FaceColor', [0.8 0.2 0.2], ...
              'FaceAlpha', 0.6, ...
              'DisplayName', 'Unknown (pi/4-DQPSK)');

    xline(threshold, 'k--', 'LineWidth', 2, 'DisplayName', 'Threshold');
    xlabel('Min Mahalanobis Distance');
    ylabel('Count');
    title('OOD Detection — Distance Distributions');
    legend('Location', 'northeast');
    grid on;

    % ── Step 9: Save results ──────────────────────────────────────────
    results.threshold            = threshold;
    results.acc_known            = acc_known;
    results.udr                  = udr;
    results.false_rejection_rate = false_rejection_rate;
    results.d_min_known          = d_min_known;
    results.d_min_unknown        = d_min_unknown;
    results.is_unk               = is_unk;
    results.true_cls             = true_cls;
    results.pred_cls             = pred_cls;
    results.classes              = cfg.classes;

    save(fullfile(cfg.data_dir, 'exp8_ood_results.mat'), '-struct', 'results');
    fprintf('\nResults saved → exp8_ood_results.mat\n');

end