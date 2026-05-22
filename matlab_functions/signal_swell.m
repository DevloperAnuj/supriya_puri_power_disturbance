function [t, y] = signal_swell(params)
% SIGNAL_SWELL  Generate a 50 Hz voltage signal with a voltage swell event.
%
%   params fields:
%     duration     – total signal length in seconds   (default 0.2)
%     fs           – sampling frequency in Hz         (default 10000)
%     amplitude    – nominal peak amplitude in p.u.   (default 1.0)
%     swell_factor – multiplicative increase [>1]     (default 1.4)
%     swell_start  – swell onset time in seconds      (default 0.05)
%     swell_end    – swell recovery time in seconds   (default 0.15)

    if ~isfield(params, 'duration'),     params.duration     = 0.2;   end
    if ~isfield(params, 'fs'),           params.fs           = 10000; end
    if ~isfield(params, 'amplitude'),    params.amplitude    = 1.0;   end
    if ~isfield(params, 'swell_factor'), params.swell_factor = 1.4;   end
    if ~isfield(params, 'swell_start'),  params.swell_start  = 0.05;  end
    if ~isfield(params, 'swell_end'),    params.swell_end    = 0.15;  end

    t = 0 : 1/params.fs : params.duration - 1/params.fs;
    y = params.amplitude * sin(2 * pi * 50 * t);

    % Apply swell: boost amplitude during event window
    swell_mask = (t >= params.swell_start) & (t <= params.swell_end);
    y(swell_mask) = y(swell_mask) * params.swell_factor;
end
