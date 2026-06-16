function sanity_check_exp3(cfg)

data = load(fullfile(cfg.data_dir, 'exp3_variable_framelen.mat'));

fprintf('=== Exp 3 Frame Length Distribution ===\n');
for f = cfg.frame_lengths
    n = sum(data.FL_test == f);
    fprintf('  frame_len=%4d : %d test samples\n', f, n);
end

% Histogram with correct bin edges
edges = [200, 384, 768, 1536, 2200];   % each frame_len falls in its own bin
figure;
histogram(data.FL_test, 'BinEdges', edges);
xlabel('Frame length (samples)');
ylabel('Count');
title('Frame length distribution in test set');
xticks([256 512 1024 2048]);

% Verify declared vs actual length consistency
fprintf('\nFirst 5 test samples — declared vs actual length:\n');
for k = 1:min(5, numel(data.X_test))
    declared = data.FL_test(k);
    actual   = size(data.X_test{k}, 2);   % [2 x flen] → dim 2 is flen
    match    = (declared == actual);
    fprintf('  Sample %d: declared=%d  actual=%d  match=%d\n', ...
        k, declared, actual, match);
end

end