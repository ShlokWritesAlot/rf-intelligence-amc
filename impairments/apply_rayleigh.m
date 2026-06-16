function r = apply_rayleigh(iq, cfg)

N  = length(iq);
fd = cfg.rayleigh_fd;
Np = cfg.rayleigh_npath;

t      = (0 : N-1);
alphas = 2*pi*rand(Np, 1);
thetas = (2*(1:Np)' - 1) * pi / (4*Np);

% Vectorised Jakes sum [Np x N]
phase_matrix = 2*pi*fd*cos(thetas)*t;
h_chan = sum(exp(1j*(phase_matrix + alphas)), 1) / sqrt(Np);

r = iq .* h_chan;
r = r / sqrt(mean(abs(r).^2));

end