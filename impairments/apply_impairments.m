function r = apply_impairments(iq, cfg, stage)
% Applies RF impairments in physically correct order:
% Multipath/fading (channel) → CFO/phase (receiver LO) → Hardware (ADC/frontend)
%
% stage: '2a' | '2b' | '2c' | '2d' | 'full'

r = iq;

switch stage
    case '2a'
        r = apply_cfo_phase(r, cfg);

    case '2b'
        r = apply_rayleigh(r, cfg);
        r = apply_cfo_phase(r, cfg);

    case '2c'
        r = apply_multipath(r, cfg);
        r = apply_rayleigh(r, cfg);
        r = apply_cfo_phase(r, cfg);

    case {'2d', 'full'}
        r = apply_multipath(r, cfg);
        r = apply_rayleigh(r, cfg);
        r = apply_cfo_phase(r, cfg);
        r = apply_hardware_impairments(r, cfg);

    otherwise
        error('apply_impairments: unknown stage ''%s''. Use ''2a'', ''2b'', ''2c'', ''2d'', or ''full''.', stage);
end

end