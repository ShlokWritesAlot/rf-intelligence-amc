function h = make_rrc_filter(cfg)

sps     = cfg.sps;
rolloff = cfg.rrc_rolloff;
span    = cfg.rrc_span;

n_taps = span * sps + 1;
t      = linspace(-span/2, span/2, n_taps);  % normalised time (symbol periods)
h      = zeros(1, n_taps);

for k = 1:n_taps
    tk = t(k);

    if tk == 0
        % L'Hopital limit at t=0
        h(k) = (1/sqrt(sps)) * (1 - rolloff + 4*rolloff/pi);

    elseif abs(abs(tk) - 1/(4*rolloff)) < 1e-6
        % Singularity neighbourhood: use analytic limit
        % (original used ==, which never fires on linspace output)
        h(k) = (rolloff / (pi * sqrt(2*sps))) * ...
            ( (1 + 2/pi)*sin(pi/(4*rolloff)) + ...
            (1 - 2/pi)*cos(pi/(4*rolloff)) );

    else
        num = sin(pi*tk*(1-rolloff)) + ...
            4*rolloff*tk*cos(pi*tk*(1+rolloff));
        den = pi * tk * (1 - (4*rolloff*tk)^2);
        h(k) = (1/sqrt(sps)) * num/den;
    end
end

% Normalise to unit DC gain (sum=1) so Tx pulse shaping preserves
% signal power. The matched Rx filter also has unit DC gain;
% together they implement a raised cosine with unit passband gain.
h = h / sum(h);

end