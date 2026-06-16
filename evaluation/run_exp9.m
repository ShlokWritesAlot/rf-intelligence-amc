function run_exp9(cfg)

    m     = load(fullfile(cfg.data_dir, 'model_phase5.mat'));
    net   = m.net;
    data  = load(fullfile(cfg.data_dir, 'exp6_full_dataset.mat'));

    X_test = data.X_test;
    Y_test = data.Y_test;
    SNR_t  = data.SNR_test;
    N_test = size(X_test, 3);

    % --- Batch inference: logits → sigmoid ---
    Y_pred_raw = zeros(N_test, cfg.num_classes, 'single');
    batch = 256;
    for i = 1:batch:N_test
        ie  = min(i+batch-1, N_test);
        Xb  = dlarray(X_test(:,:,i:ie), 'CTB');   % FIX: 'CTB'
        out = extractdata(forward(net, Xb));        % [n_cls x batch]
        Y_pred_raw(i:ie,:) = sigmoid(out)';         % sigmoid on logits; transpose to [batch x n_cls]
    end

    thresh_cls    = 0.5;
    Y_pred_bin    = Y_pred_raw >= thresh_cls;
    [~, true_cls] = max(Y_test,     [], 2);
    [~, pred_cls] = max(Y_pred_raw, [], 2);

    % Separate single-label and multi-label samples for fair evaluation
    label_counts    = sum(Y_test, 2);
    single_mask     = label_counts == 1;
    multi_mask      = label_counts >= 2;

    % --- 1. Overall accuracy (single-label samples only) ---
    acc_single = mean(pred_cls(single_mask) == true_cls(single_mask));
    fprintf('Overall accuracy (single-label): %.2f%%\n', acc_single*100);

    % --- 2. Per-class precision, recall, F1 ---
    fprintf('\n%-10s  Prec    Rec     F1\n', 'Class');
    fprintf('%s\n', repmat('-',1,38));
    for c = 1:cfg.num_classes
        tp = sum(Y_pred_bin(:,c)==1 & Y_test(:,c)==1);
        fp = sum(Y_pred_bin(:,c)==1 & Y_test(:,c)==0);
        fn = sum(Y_pred_bin(:,c)==0 & Y_test(:,c)==1);
        prec = tp / max(tp+fp, 1);
        rec  = tp / max(tp+fn, 1);
        f1   = 2*prec*rec / max(prec+rec, 1e-6);
        fprintf('%-10s  %.3f   %.3f   %.3f\n', cfg.classes{c}, prec, rec, f1);
    end

    % --- 3. Confusion matrix (single-label only — multi-label is ill-defined here) ---
    C = confusionmat(true_cls(single_mask), pred_cls(single_mask));
    figure;
    confusionchart(C, cfg.classes, ...
        'Title','Confusion Matrix (single-label test samples)', ...
        'RowSummary','row-normalized', ...
        'ColumnSummary','column-normalized');

    % --- 4. SNR-wise accuracy curve ---
    snr_vals = cfg.snr_vals;
    snr_acc  = zeros(size(snr_vals));
    for si = 1:numel(snr_vals)
        mask = single_mask & (abs(SNR_t - snr_vals(si)) < 1);
        if sum(mask) > 0
            snr_acc(si) = mean(pred_cls(mask) == true_cls(mask));
        end
    end

    figure;
    plot(snr_vals, snr_acc*100, 'b-o', 'LineWidth', 1.5, 'MarkerSize', 5);
    xlabel('SNR (dB)'); ylabel('Accuracy (%)');
    title('Classification accuracy vs SNR (single-label)');
    grid on; ylim([0 105]);
    yline(90, 'r--', '90% threshold');

    % --- 5. Per-class SNR curves ---
    figure; hold on;
    colors = lines(cfg.num_classes);
    for c = 1:cfg.num_classes
        cls_acc = zeros(size(snr_vals));
        for si = 1:numel(snr_vals)
            mask = single_mask & (abs(SNR_t - snr_vals(si)) < 1) & (true_cls == c);
            if sum(mask) > 0
                cls_acc(si) = mean(pred_cls(mask) == c);
            end
        end
        plot(snr_vals, cls_acc*100, '-', 'Color', colors(c,:), ...
             'LineWidth', 1.2, 'DisplayName', cfg.classes{c});
    end
    legend('Location','southeast');
    xlabel('SNR (dB)'); ylabel('Accuracy (%)');
    title('Per-class accuracy vs SNR');
    grid on;

    % --- 6. Multi-label exact-match accuracy ---
    if sum(multi_mask) > 0
        ml_correct = all(Y_pred_bin(multi_mask,:) == Y_test(multi_mask,:), 2);
        fprintf('\nMulti-label exact-match accuracy: %.2f%%\n', mean(ml_correct)*100);
        fprintf('Multi-label samples in test set: %d\n', sum(multi_mask));
    end

    % --- 7. Save ---
    results.acc_single  = acc_single;
    results.snr_vals    = snr_vals;
    results.snr_acc     = snr_acc;
    results.conf_matrix = C;
    results.classes     = cfg.classes;
    save(fullfile(cfg.data_dir, 'exp9_results.mat'), '-struct', 'results');
    fprintf('\nResults saved.\n');

end