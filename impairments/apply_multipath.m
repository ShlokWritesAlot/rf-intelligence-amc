function r = apply_multipath(iq, cfg)

N         = length(iq);
n_taps    = cfg.mp_n_taps;
delay_max = cfg.mp_delay_max * cfg.sps;
dop_max   = cfg.doppler_max;

delays    = round(rand(1, n_taps) * delay_max);
tap_gains = (randn(1, n_taps) + 1j*randn(1, n_taps)) / (sqrt(2) * sqrt(n_taps));
fds       = dop_max * (2*rand(1, n_taps) - 1);

t = (0 : N-1);

sig_matrix = zeros(n_taps, N);
for tap = 1:n_taps
    d = delays(tap);
    if d == 0
        sig_matrix(tap, :) = iq;
    else
        sig_matrix(tap, :) = [zeros(1,d), iq(1:N-d)];
    end
end

doppler_matrix = exp(1j * 2*pi * fds.' * t);
gain_matrix    = tap_gains.' .* doppler_matrix;
r              = sum(gain_matrix .* sig_matrix, 1);
r              = r / sqrt(mean(abs(r).^2));

end