function set_matlab_path()
root = fileparts(mfilename('fullpath'));
root = fileparts(root);

addpath(root);
addpath(fullfile(root, 'signal_generation'));
addpath(fullfile(root, 'impairments'));
addpath(fullfile(root, 'dataset_generation'));
addpath(fullfile(root, 'model'));
addpath(fullfile(root, 'ood'));
addpath(fullfile(root, 'evaluation'));
addpath(fullfile(root, 'sanity_checks'));
addpath(fullfile(root, 'utils'));

fprintf('Path set.\n');
end