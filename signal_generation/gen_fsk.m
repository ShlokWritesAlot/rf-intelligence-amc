function iq = gen_fsk(mod_type, cfg)

sps   = cfg.sps;
flen  = cfg.frame_len;
h_idx = cfg.fsk_mod_idx;   % renamed from h to avoid shadowing filter variable

% Extra symbols to absorb Gaussian pulse tail for GFSK
gfsk_extra = 4;   % Gaussian pulse has ~4-symbol support
n_sym = ceil(flen / sps) + gfsk_extra;

bits    = randi([0 1], 1, n_sym);
symbols = 2*bits - 1;    % {0,1} → {-1,+1}

% --- Frequency pulse shaping ---
if strcmp(mod_type, 'GFSK')
    bt  = cfg.gfsk_bt;
    % Gaussian frequency pulse: support over 4 symbol periods
    t_p = linspace(-2, 2, 4*sps + 1);
    Q   = @(x) 0.5 * erfc(x / sqrt(2));
    pulse = Q(2*pi*bt*(t_p - 0.5)/sqrt(log(2))) - ...
        Q(2*pi*bt*(t_p + 0.5)/sqrt(log(2)));
    pulse = pulse / sum(pulse);   % unit area: integral of freq pulse = 1 symbol
else
    % Rectangular pulse: uniform frequency over exactly one symbol period
    pulse = ones(1, sps) / sps;
end

% Upsample symbols
sym_up            = zeros(1, n_sym * sps);
sym_up(1:sps:end) = symbols;

% Convolve with frequency pulse
freq_sig_full = conv(sym_up, pulse, 'full');

% Trim to n_sym*sps samples.
% The rectangular pulse is exactly sps samples; 'full' length = n_sym*sps + sps - 1.
% The Gaussian pulse is 4*sps+1 samples; 'full' length = n_sym*sps + 4*sps.
% We take n_sym*sps samples — the last gfsk_extra symbols absorb the tail artefact.
freq_sig = freq_sig_full(1 : n_sym * sps);

% Integrate frequency to get phase.
% Phase increment per sample = freq_sample * pi * h_idx
% (pulse already has 1/sps built in via normalisation, giving radians/sample)
% BUG FIX: original code divided by sps again here, making phase too small by sps.
phase = cumsum(freq_sig) * pi * h_idx;

% Generate complex baseband signal
sig = exp(1j * phase);

% Trim: take flen samples from steady-state region (skip gfsk_extra/2 symbols
% of run-in at the start to avoid pulse edge effects)
skip = floor(gfsk_extra/2) * sps;
if skip + flen > length(sig)
    error('gen_fsk: not enough samples. Increase n_sym.');
end
iq = sig(skip+1 : skip+flen);

% Normalise to unit power (FSK is constant envelope so this is ~1 already,
% but normalise explicitly to honour the unit-power contract)
iq = iq / sqrt(mean(abs(iq).^2));

end