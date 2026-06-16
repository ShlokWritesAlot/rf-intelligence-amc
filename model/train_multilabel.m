function net = train_multilabel(net, X_train, Y_train, X_val, Y_val, cfg, phase)
% Custom Adam training loop for multi-label BCE loss.
% X_train: [2 x frame_len x N_train], single
% Y_train: [N_train x n_cls], single

n_epochs  = 50;
batch_sz  = 64;
base_lr   = 5e-4;
drop_factor = 0.5;
drop_period = 15;
n_train   = size(X_train, 3);   % N is dim 3 in [2 x frame_len x N]
n_batches = floor(n_train / batch_sz);

% Adam state
averageGrad   = [];
averageSqGrad = [];
iteration     = 0;

best_val_loss = inf;
best_net      = net;
lr            = base_lr;

for epoch = 1:n_epochs

    if mod(epoch, drop_period) == 0
        lr = lr * drop_factor;
    end

    perm = randperm(n_train);

    epoch_loss = 0;
    for b = 1:n_batches
        iteration = iteration + 1;
        bidx = perm((b-1)*batch_sz+1 : b*batch_sz);

        % [2 x frame_len x batch_sz] → dlarray 'CTB'
        X_b = dlarray(X_train(:,:,bidx), 'CTB');
        % [batch_sz x n_cls] → no spatial label needed for loss computation
        Y_b = Y_train(bidx, :);   % plain single array

        [loss, grads] = dlfeval(@bce_loss_fn, net, X_b, Y_b);

        % Adam update with proper state tracking
        [net, averageGrad, averageSqGrad] = adamupdate( ...
            net, grads, averageGrad, averageSqGrad, iteration, lr);

        epoch_loss = epoch_loss + extractdata(loss);
    end

    % Validation loss
    X_v   = dlarray(X_val, 'CTB');
    v_loss = extractdata(dlfeval(@bce_loss_fn, net, X_v, Y_val));

    fprintf('Epoch %3d | Train BCE: %.4f | Val BCE: %.4f | LR: %.2e\n', ...
        epoch, epoch_loss/n_batches, v_loss, lr);

    if v_loss < best_val_loss
        best_val_loss = v_loss;
        best_net      = net;
    end
end

net = best_net;

end

% =========================================================
function [loss, grads] = bce_loss_fn(net, X, Y_true)
% X:      dlarray [2 x frame_len x batch_sz, 'CTB']
% Y_true: plain [batch_sz x n_cls] single array
% Applies sigmoid to logits inside the loss function.

logits = forward(net, X);       % [n_cls x batch_sz], raw logits from fc_out
Y_pred = sigmoid(logits);       % apply sigmoid here, not as a layer

% Transpose Y_pred to [batch_sz x n_cls] to match Y_true
Y_pred_t = Y_pred.';

eps  = 1e-7;
loss = -mean( Y_true .* log(Y_pred_t + eps) + ...
    (1 - Y_true) .* log(1 - Y_pred_t + eps), 'all');

grads = dlgradient(loss, net.Learnables);

end