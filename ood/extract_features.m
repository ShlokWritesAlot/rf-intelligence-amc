function feats = extract_features(net, X)
% X:     [2 x frame_len x N], single
% Returns: [N x 128], single
% Extracts 128-d feature vector from fc1 layer.

N     = size(X, 3);
feats = zeros(N, 128, 'single');
batch = 128;

for i = 1:batch:N
    idx_end = min(i+batch-1, N);
  
    X_b = dlarray(X(:,:,i:idx_end), 'CTB');   % FIX: 'CTB' not 'CBT'

    % Use activations() for DAGNetwork or forward() for dlnetwork
    if isa(net, 'dlnetwork')
        out = forward(net, X_b, 'Outputs', 'fc1');
        out = extractdata(out);   % [128 x n_b]
    else
        % DAGNetwork
        out = activations(net, X(:,:,i:idx_end), 'fc1', ...
            'OutputAs', 'rows');   % [n_b x 128]
        out = out';   % [128 x n_b]
    end

    feats(i:idx_end,:) = out';   % [n_b x 128]
end

end