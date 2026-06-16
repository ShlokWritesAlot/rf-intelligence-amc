function [pred_cls, is_unknown, d_min] = predict_with_ood(net, X, maha, threshold)
% X: [2 x frame_len x N]
% Features are L2-normalised — must match normalisation used in fit_mahalanobis.

feats = extract_features(net, X);

% L2 normalise (must be consistent with fit_mahalanobis)
norms = sqrt(sum(feats.^2, 2)) + 1e-8;
feats = feats ./ norms;

n     = size(feats, 1);
n_cls = size(maha.mu, 1);
D     = zeros(n, n_cls);

% Normalise class means too (they were fit on normalised features)
mu_norm = maha.mu ./ (sqrt(sum(maha.mu.^2, 2)) + 1e-8);

for c = 1:n_cls
    diff   = feats - mu_norm(c,:);
    D(:,c) = sum((diff * maha.inv_cov) .* diff, 2);
end

[d_min, pred_cls] = min(D, [], 2);
is_unknown        = d_min > threshold;

% Use n_cls+1 as UNKNOWN sentinel (not 0, which is invalid MATLAB index)
pred_cls(is_unknown) = n_cls + 1;

end