function r = add_awgn(iq, snr_db)
% Adds complex AWGN to a unit-power signal at the specified SNR.
% PRECONDITION: mean(abs(iq).^2) must equal 1.0 (enforced by all generators).
% Complex AWGN: noise = n_I + j*n_Q, each component ~ N(0, noise_var/2).
% Total noise power = noise_var = 1/snr_linear.

% Defensive check: warn if signal is not unit power
sig_power = mean(abs(iq).^2);
if abs(sig_power - 1.0) > 0.05
    warning('add_awgn:power', ...
        'Input signal power = %.4f (expected 1.0). SNR will be inaccurate.', ...
        sig_power);
end

snr_linear = 10^(snr_db / 10);
noise_var  = 1 / snr_linear;

% Factor of 2 inside sqrt: splits noise_var equally between I and Q
noise = sqrt(noise_var / 2) * (randn(size(iq)) + 1j*randn(size(iq)));

r = iq + noise;

end