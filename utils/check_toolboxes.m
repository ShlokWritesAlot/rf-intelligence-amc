function check_toolboxes()
required = {
    'Deep Learning Toolbox',       'trainNetwork';
    'Signal Processing Toolbox',   'butter';
    'Communications Toolbox',      'qammod';
    'Statistics and ML Toolbox',   'fitcdiscr';
    };

fprintf('%-35s  %s\n', 'Toolbox', 'Status');
fprintf('%s\n', repmat('-', 1, 50));
all_ok = true;
for i = 1:size(required, 1)
    name   = required{i, 1};
    testfn = required{i, 2};
    ok     = exist(testfn, 'file') || exist(testfn, 'builtin');
    if ok
        status = 'OK';
    else
        status = 'MISSING';
        all_ok = false;
    end
    fprintf('%-35s  %s\n', name, status);
end

if ~all_ok
    warning('One or more required toolboxes are missing.');
else
    fprintf('\nAll toolboxes present.\n');
end
end