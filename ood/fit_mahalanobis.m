function maha = fit_mahalanobis(feats, labels, cfg)
% feats:  [N x 128], L2-normalised before calling
% labels: [N x num_classes] one-hot

n_cls = cfg.num_classes;
d     = size(feats, 2);

maha.mu  = zeros(n_cls, d);
S_shared = zeros(d, d);

[~, cls_idx] = max(labels, [], 2);
N_total = size(feats, 1);

for c = 1:n_cls
    mask         = cls_idx == c;
    fc           = feats(mask, :);
    maha.mu(c,:) = mean(fc, 1);
    diff_c       = fc - maha.mu(c,:);
    S_shared     = S_shared + diff_c' * diff_c;
end

% Normalise by N (max likelihood) then regularise
S_shared     = S_shared / N_total;
S_shared     = S_shared + 1e-5 * eye(d);   % increased regularisation for stability

% Use mldivide instead of inv() for numerical stability
maha.inv_cov = S_shared \ eye(d);
maha.classes = cfg.classes;

end