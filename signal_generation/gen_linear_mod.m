function iq = gen_linear_mod(mod_type, cfg)

sps  = cfg.sps;
flen = cfg.frame_len;

% Extra symbols to cover RRC filter transient (both edges).
% 'same' conv centred output: transient = floor(filter_len/2) = rrc_span*sps/2.
% We need flen samples of steady-state, so generate enough symbols
% that after trimming the transient we have at least flen samples left.
n_sym = ceil(flen / sps) + cfg.rrc_span;

switch mod_type
    case 'BPSK'
        M = 2;
        constellation = [-1+0j, 1+0j];

    case 'QPSK'
        M = 4;
        % 45-degree rotated Gray-coded QPSK
        constellation = (1/sqrt(2)) * [1+1j, -1+1j, -1-1j, 1-1j];

    case '8PSK'
        M = 8;
        % Symmetric 8PSK starting at pi/8 (avoids points on real/imag axes,
        % improves Gray code mapping)
        angles = pi/8 + (0:7) * 2*pi/8;
        constellation = exp(1j*angles);

    case '16QAM'
        M = 16;
        pts = [-3,-1,1,3];
        [re,im] = meshgrid(pts, pts);
        constellation = (re(:) + 1j*im(:)).';
        constellation = constellation / sqrt(mean(abs(constellation).^2));

    case '64QAM'
        M = 64;
        pts = -7:2:7;
        [re,im] = meshgrid(pts, pts);
        constellation = (re(:) + 1j*im(:)).';
        constellation = constellation / sqrt(mean(abs(constellation).^2));

    otherwise
        error('gen_linear_mod: unknown modulation %s', mod_type);
end

% Random symbol indices
idx     = randi(M, 1, n_sym);
symbols = constellation(idx);

% Upsample: insert zeros between symbols
upsampled            = zeros(1, n_sym * sps);
upsampled(1:sps:end) = symbols;

% RRC pulse shaping
h   = make_rrc_filter(cfg);
sig = conv(upsampled, h, 'same');

% Trim: discard the first rrc_span*sps/2 samples (filter run-in).
% 'same' conv aligns the filter centre at sample 1 of upsampled,
% so the first floor(filter_len/2) = rrc_span*sps/2 output samples
% are partially transient.
trim_start = floor(cfg.rrc_span * sps / 2) + 1;
trim_end   = trim_start + flen - 1;

if trim_end > length(sig)
    error('gen_linear_mod: not enough samples after trim. Increase n_sym or reduce frame_len.');
end

iq = sig(trim_start : trim_end);

% Normalise to unit power
iq = iq / sqrt(mean(abs(iq).^2));

end