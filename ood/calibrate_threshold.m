function threshold = calibrate_threshold(net, maha, ...
    X_known, Y_known, ...
    X_unknown, target_fpr)

feats_k = extract_features(net, X_known);
feats_u = extract_features(net, X_unknown);

feats_k = feats_k ./ (sqrt(sum(feats_k.^2, 2)) + 1e-8);
feats_u = feats_u ./ (sqrt(sum(feats_u.^2, 2)) + 1e-8);

n_cls   = size(maha.mu, 1);
mu_norm = maha.mu ./ (sqrt(sum(maha.mu.^2, 2)) + 1e-8);

D_k = zeros(size(feats_k, 1), n_cls);
D_u = zeros(size(feats_u, 1), n_cls);

for c = 1:n_cls
    dk       = feats_k - mu_norm(c, :);
    D_k(:,c) = sum((dk * maha.inv_cov) .* dk, 2);
    du       = feats_u - mu_norm(c, :);
    D_u(:,c) = sum((du * maha.inv_cov) .* du, 2);
end

d_min_k = min(D_k, [], 2);
d_min_u = min(D_u, [], 2);

% Use Y_known to get true class indices for accuracy tracking
[~, pred_known] = min(D_k, [], 2);
[~, true_known] = max(Y_known, [], 2);

all_distances = [d_min_k; d_min_u];
thresholds    = linspace(max(all_distances), min(all_distances), 500);
best_thresh   = thresholds(end);

for t = thresholds
    fpr = mean(d_min_u <= t);
    if fpr <= target_fpr
        best_thresh = t;

        % Now use Y_known: check accuracy and FRR at this threshold
        accepted_mask = d_min_k <= t;
        frr           = mean(~accepted_mask);

        if sum(accepted_mask) > 0
            acc_at_thresh = mean(pred_known(accepted_mask) == ...
                true_known(accepted_mask));
        else
            acc_at_thresh = 0;
        end

        fprintf('At threshold %.4f: FPR=%.2f%%  FRR=%.2f%%  KnownAcc=%.2f%%\n', ...
            t, fpr*100, frr*100, acc_at_thresh*100);
        break;
    end
end

actual_fpr = mean(d_min_u <= best_thresh);
actual_frr = mean(d_min_k > best_thresh);

fprintf('Calibrated threshold: %.4f  (FPR=%.2f%%  FRR=%.2f%%)\n', ...
    best_thresh, actual_fpr*100, actual_frr*100);

if actual_frr > 0.10
    warning('calibrate_threshold:high_frr', ...
        'FRR = %.1f%% — threshold rejecting >10%% of known samples. Consider raising target_fpr.', actual_frr*100);
end

threshold = best_thresh;

end