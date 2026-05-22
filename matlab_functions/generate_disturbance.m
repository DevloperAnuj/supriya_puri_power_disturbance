function [t, y] = generate_disturbance(type, params)
% GENERATE_DISTURBANCE  Wrapper that dispatches to individual signal generators.
%
%   Inputs:
%     type   – disturbance type string: 'sag' | 'swell' | 'harmonic' | 'normal'
%     params – struct forwarded to the selected generator (see each .m file)
%
%   Outputs:
%     t – time vector (seconds)
%     y – voltage signal (p.u.)

    switch lower(type)
        case 'sag'
            [t, y] = signal_sag(params);
        case 'swell'
            [t, y] = signal_swell(params);
        case 'harmonic'
            [t, y] = signal_harmonic(params);
        otherwise
            [t, y] = signal_normal(params);
    end
end
