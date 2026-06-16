function iq = gen_ofdm(cfg)

nfft   = cfg.ofdm_nfft;
cp_len = cfg.ofdm_cp_len;
flen   = cfg.frame_len;

sym_len = nfft + cp_len;

% Dynamically compute nsym so we always generate >= flen samples
% without tiling (tiling breaks CP periodicity at tile boundaries).
nsym = ceil(flen / sym_len) + 1;   % +1 for trim headroom

sig_buffer = zeros(1, nsym * sym_len);

for s = 1:nsym
    % Random QPSK data on all subcarriers
    bits    = randi([0 3], nfft, 1);
    qpsk    = exp(1j*(2*bits+1)*pi/4) / sqrt(2);   % unit power per subcarrier

    % IFFT with unitary scaling: preserves per-sample power
    td_sym  = ifft(qpsk, nfft) * sqrt(nfft);       % column vector, length nfft

    % Cyclic prefix: copy last cp_len samples to front
    cp      = td_sym(end - cp_len + 1 : end);
    ofdm_s  = [cp; td_sym];                         % column, length sym_len

    idx_start = (s-1)*sym_len + 1;
    sig_buffer(idx_start : idx_start + sym_len - 1) = ofdm_s(:).';
end

% Take exactly flen samples from the start (no tiling needed now)
sig = sig_buffer(1 : flen);

iq = sig / sqrt(mean(abs(sig).^2));

end