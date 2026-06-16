function r = apply_hardware_impairments(iq, cfg)

N = length(iq);

% --- IQ Amplitude and Phase Imbalance ---
amp_imb_db = cfg.iq_amp_imb_db(1) + diff(cfg.iq_amp_imb_db) * rand();
phi_imb    = cfg.iq_phase_imb(1)  + diff(cfg.iq_phase_imb)  * rand();

alpha = 10^(amp_imb_db/20);   % amplitude ratio (I=1, Q=alpha)
I_sig = real(iq);
Q_sig = imag(iq);
I_out = I_sig;
Q_out = alpha * (I_sig*sin(phi_imb) + Q_sig*cos(phi_imb));
iq    = I_out + 1j*Q_out;

% --- DC Offset ---
dc_i = cfg.dc_offset_range(1) + diff(cfg.dc_offset_range) * rand();
dc_q = cfg.dc_offset_range(1) + diff(cfg.dc_offset_range) * rand();
iq   = iq + (dc_i + 1j*dc_q);

% --- Phase Noise (Wiener process) ---
% phase_noise_std is RMS phase increment per sample (radians/sqrt(sample)).
% Recommend 0.002 for realism; 0.02 gives ~37deg RMS drift at sample 1024.
pn = cumsum(cfg.phase_noise_std * randn(1, N));
iq = iq .* exp(1j * pn);

% --- Sample Clock Mismatch ---
ppm       = cfg.clock_ppm(1) + diff(cfg.clock_ppm) * rand();
alpha_clk = 1 + ppm*1e-6;
t_orig    = 0 : N-1;
t_new     = t_orig * alpha_clk;
t_new     = min(t_new, N-1);   % clamp to avoid extrapolation

% interp1 handles complex signals correctly (interpolates I and Q separately)
r = interp1(t_orig, iq, t_new, 'linear', iq(end));
% Use iq(end) as fill value (not 0) to avoid introducing a spurious edge
r = r / sqrt(mean(abs(r).^2));

end