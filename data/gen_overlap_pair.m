% =========================================================
% gen_overlap_pair.m
% =========================================================

function [r, label] = gen_overlap_pair(cfg, cls_a, cls_b, snr_db)

% Signal A: unit power, independent impairments
iq_a = generate_single_iq(cls_a, cfg);
iq_a = apply_impairments(iq_a, cfg, 'full');

% Signal B: unit power, independent impairments, random power offset
iq_b = generate_single_iq(cls_b, cfg);
iq_b = apply_impairments(iq_b, cfg, 'full');

% Power ratio: pwr_db is dB power ratio of B relative to A.
% Amplitude ratio = 10^(pwr_db/20).
pwr_db  = cfg.overlap_power_range(1) + diff(cfg.overlap_power_range) * rand();
amp_ratio = 10^(pwr_db/20);
iq_b    = iq_b * amp_ratio;

% Sum signals
combined = iq_a + iq_b;

% FIX: normalise combined signal to unit power before add_awgn.
% Without this, SNR is ambiguous for multi-signal case.
combined = combined / sqrt(mean(abs(combined).^2));

r = add_awgn(combined, snr_db);

% Multi-label ground truth
label        = zeros(1, cfg.num_classes);
idx_a        = find(strcmp(cfg.classes, cls_a));
idx_b        = find(strcmp(cfg.classes, cls_b));
label(idx_a) = 1;
label(idx_b) = 1;
% Note: if cls_a == cls_b (e.g., OFDM+OFDM), label has one active bit.
% This is correct: we are detecting the presence of OFDM, not how many.

end
