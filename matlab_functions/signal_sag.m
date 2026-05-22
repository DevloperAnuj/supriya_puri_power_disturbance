function [t, y] = signal_sag(params)
% SIGNAL_SAG  Generate a 50 Hz voltage signal with a voltage sag event.
%
%   params fields:
%     duration   – total signal length in seconds     (default 0.2)
%     fs         – sampling frequency in Hz           (default 10000)
%     amplitude  – nominal peak amplitude in p.u.     (default 1.0)
%     depth      – sag depth as fraction [0,1]        (default 0.4)
%     sag_start  – sag onset time in seconds          (default 0.05)
%     sag_end    – sag recovery time in seconds       (default 0.15)

    if ~isfield(params, 'duration'),   params.duration   = 0.2;   end
    if ~isfield(params, 'fs'),         params.fs         = 10000; end
    if ~isfield(params, 'amplitude'),  params.amplitude  = 1.0;   end
    if ~isfield(params, 'depth'),      params.depth      = 0.4;   end
    if ~isfield(params, 'sag_start'),  params.sag_start  = 0.05;  end
    if ~isfield(params, 'sag_end'),    params.sag_end    = 0.15;  end

    t  = 0 : 1/params.fs : params.duration - 1/params.fs;
    y  = params.amplitude * sin(2 * pi * 50 * t);

    % Apply sag: multiply amplitude by (1 - depth) during event window
    sag_mask = (t >= params.sag_start) & (t <= params.sag_end);
    y(sag_mask) = y(sag_mask) * (1 - params.depth);
end
