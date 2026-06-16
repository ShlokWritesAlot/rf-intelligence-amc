function r = insert_burst(iq_full, snr_db, occupancy)
% Places a signal burst within a noise frame.
% iq_full   : unit-power IQ signal of length frame_len
% snr_db    : SNR for the burst region
% occupancy : fraction of frame occupied [0.2 – 1.0]
%
% The non-burst region contains only AWGN at the same noise power level.
% Total frame power varies with occupancy — this is an intentional
% discriminating feature for burst detection.

N         = length(iq_full);
burst_len = floor(occupancy * N);
burst_len = max(burst_len, 1);   % guard against zero-length burst

% Random start: burst must fit entirely within frame
max_start  = N - burst_len;
burst_start = randi([1, max(1, max_start)]);
burst_end   = burst_start + burst_len - 1;

% Generate noise for entire frame
snr_lin   = 10^(snr_db/10);
noise_var = 1 / snr_lin;
noise     = sqrt(noise_var/2) * (randn(1,N) + 1j*randn(1,N));

% Insert burst (first burst_len samples of the signal)
r = noise;
r(burst_start:burst_end) = r(burst_start:burst_end) + iq_full(1:burst_len);

end