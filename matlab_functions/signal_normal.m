function [t, y] = signal_normal(params)
% SIGNAL_NORMAL  Generate a pure 50 Hz sinusoidal voltage signal.
%
%   params fields:
%     duration  – signal length in seconds   (default 0.2)
%     fs        – sampling frequency in Hz   (default 10000)
%     amplitude – peak amplitude in p.u.     (default 1.0)

    if ~isfield(params, 'duration'),  params.duration  = 0.2;   end
    if ~isfield(params, 'fs'),        params.fs        = 10000; end
    if ~isfield(params, 'amplitude'), params.amplitude = 1.0;   end

    t = 0 : 1/params.fs : params.duration - 1/params.fs;
    y = params.amplitude * sin(2 * pi * 50 * t);
end
