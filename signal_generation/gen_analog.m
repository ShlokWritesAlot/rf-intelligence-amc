function iq = gen_analog(mod_type, cfg)
flen = cfg.frame_len;

% Bandlimited noise message signal (approximates voice/audio spectrum)
msg_raw = randn(1, flen);
[b, a]  = butter(4, 0.1);
message = filter(b, a, msg_raw);
message = message - mean(message);

peak = max(abs(message));
if peak < 1e-6
    message = randn(1, flen);
    message = message - mean(message);
    peak    = max(abs(message));
end
message = message / peak;

switch mod_type
    case 'FM'
        kf    = cfg.fm_deviation;
        phase = cumsum(message) * 2*pi*kf;
        sig   = exp(1j * phase);

    case 'DSB-AM'
        ka  = cfg.am_mod_idx;
        phi = 2*pi*rand();
        sig = (1 + ka*message) .* exp(1j * phi);
        if any(1 + ka*message <= 0)
            warning('gen_analog:DSB_AM', ...
                'Over-modulation detected. Reduce am_mod_idx.');
        end

    case 'SSB-AM'
        ka      = cfg.am_mod_idx;
        % Analytic signal of message via Hilbert transform
        % real part = message, imag part = Hilbert(message)
        msg_analytic = hilbert(message);
        % SSB-USB (upper sideband):
        % s(t) = (1 + ka*m(t))*cos - ka*mh(t)*sin
        % In complex baseband: s(t) = (1 + ka*m(t)) + j*ka*mh(t)
        % This keeps the upper sideband and suppresses the lower
        I_ssb = 1 + ka * real(msg_analytic);
        Q_ssb =     ka * imag(msg_analytic);
        sig   = I_ssb + 1j*Q_ssb;
        % Random carrier phase rotation
        phi   = 2*pi*rand();
        sig   = sig .* exp(1j * phi);
end

iq = sig / sqrt(mean(abs(sig).^2));
end