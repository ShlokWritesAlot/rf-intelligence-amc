function iq = generate_single_iq(cls, cfg)

switch cls
    case {'BPSK','QPSK','8PSK','16QAM','64QAM'}
        iq = gen_linear_mod(cls, cfg);

    case {'GFSK','CPFSK'}
        iq = gen_fsk(cls, cfg);

    case {'FM','DSB-AM','SSB-AM'}
        iq = gen_analog(cls, cfg);

    case 'OFDM'
        iq = gen_ofdm(cfg);

    otherwise
        error('generate_single_iq: unknown class %s', cls);
end

end