function r = apply_cfo_phase(iq, cfg)

N = length(iq);

assert(numel(cfg.cfo_range) == 2, 'cfo_range must be a 2-element vector');
assert(numel(cfg.phase_offset_range) == 2, 'phase_offset_range must be 2-element');

cfo = cfg.cfo_range(1) + diff(cfg.cfo_range) * rand();
phi = cfg.phase_offset_range(1) + diff(cfg.phase_offset_range) * rand();

t = 0 : N-1;
r = iq .* exp(1j * (2*pi*cfo*t + phi));

end