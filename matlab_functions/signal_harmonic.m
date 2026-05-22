function [t, y] = signal_harmonic(params)
% SIGNAL_HARMONIC  Generate a 50 Hz voltage signal with harmonic distortion.
%   Adds 3rd, 5th, and 7th harmonic components.
%
%   params fields:
%     duration   – total signal length in seconds     (default 0.2)
%     fs         – sampling frequency in Hz           (default 10000)
%     amplitude  – fundamental peak amplitude in p.u. (default 1.0)
%     thd_target – approximate THD in percent         (default 25)
%                  (used to scale harmonic amplitudes)

    if ~isfield(params, 'duration'),   params.duration   = 0.2;   end
    if ~isfield(params, 'fs'),         params.fs         = 10000; end
    if ~isfield(params, 'amplitude'),  params.amplitude  = 1.0;   end
    if ~isfield(params, 'thd_target'), params.thd_target = 25;    end

    t = 0 : 1/params.fs : params.duration - 1/params.fs;

    % Harmonic orders and relative weights (3rd dominant, 5th, 7th smaller)
    harm_orders  = [3, 5, 7];
    harm_weights = [0.6, 0.3, 0.1];           % must sum to 1 for normalisation

    % Scale individual harmonics so total THD ≈ thd_target %
    thd_frac   = params.thd_target / 100;
    harm_amps  = params.amplitude * thd_frac * harm_weights;

    y = params.amplitude * sin(2 * pi * 50 * t);
    for k = 1 : numel(harm_orders)
        y = y + harm_amps(k) * sin(2 * pi * 50 * harm_orders(k) * t);
    end
end
