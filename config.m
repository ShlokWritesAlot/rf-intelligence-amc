function cfg = config()

% --- Classes ---
cfg.classes     = {'BPSK','QPSK','8PSK','16QAM','64QAM', ...
    'GFSK','CPFSK','DSB-AM','FM','OFDM', 'SSB-AM'};   
cfg.num_classes = numel(cfg.classes);

% --- Sample rate ---
cfg.fs = 1.0;

% --- Frame lengths ---
cfg.frame_lengths = [256, 512, 1024, 2048];
cfg.frame_len     = 1024;

% --- SNR range ---
cfg.snr_min  = -20;
cfg.snr_max  =  30;
cfg.snr_step =   2;
cfg.snr_vals = cfg.snr_min : cfg.snr_step : cfg.snr_max;  % 26 bins

% --- Symbol rates ---
cfg.sps = 8;

% --- RRC filter ---
cfg.rrc_rolloff = 0.35;
cfg.rrc_span    = 10;

% --- GFSK / CPFSK ---
cfg.fsk_mod_idx = 0.5;
cfg.gfsk_bt     = 0.3;

% --- FM ---
cfg.fm_deviation = 0.3;

% --- DSB-AM ---
cfg.am_mod_idx = 0.85;

% --- OFDM ---
cfg.ofdm_nfft   = 64;
cfg.ofdm_cp_len = 16;

% --- Dataset size ---
cfg.samples_per_class = 500;
cfg.train_ratio       = 0.70;
cfg.val_ratio         = 0.15;

% --- Output path ---
cfg.data_dir = fullfile(pwd, 'data');
if ~exist(cfg.data_dir, 'dir'), mkdir(cfg.data_dir); end

% --- OFDM frame length validation ---
ofdm_min_samples = cfg.ofdm_nfft + cfg.ofdm_cp_len;
if min(cfg.frame_lengths) < ofdm_min_samples
    warning('config:ofdm', ...
        'Minimum frame_len (%d) < one OFDM symbol (%d). OFDM will tile.', ...
        min(cfg.frame_lengths), ofdm_min_samples);
end

% --- Stage 2a: CFO + Phase Offset ---
cfg.cfo_range          = [-0.05, 0.05];
cfg.phase_offset_range = [0, 2*pi];

% --- Stage 2b: Rayleigh fading ---
cfg.rayleigh_fd    = 0.01;
cfg.rayleigh_npath = 8;

% --- Stage 2c: Multipath + Doppler ---
cfg.mp_n_taps    = 6;
cfg.mp_delay_max = 6;
cfg.doppler_max  = 0.01;

% --- Stage 2d: Hardware impairments ---
cfg.iq_amp_imb_db   = [0, 3];
cfg.iq_phase_imb    = [0, 10*pi/180];
cfg.dc_offset_range = [-0.1, 0.1];
cfg.phase_noise_std = 0.002;           % CORRECTED from 0.02
cfg.clock_ppm       = [-30, 30];

% --- Exp 5: overlap ---
cfg.overlap_start_ratio = 0.10;
cfg.overlap_power_range = [-15, 0];

end