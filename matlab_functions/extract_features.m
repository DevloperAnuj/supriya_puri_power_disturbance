function features = extract_features(signal)
% EXTRACT_FEATURES  Compute power-quality features from a voltage signal.
%
%   Input:
%     signal – row or column vector of voltage samples (assumed Fs = 10000 Hz)
%
%   Output struct fields:
%     fundamental_mag  – FFT magnitude at 50 Hz fundamental
%     rms_value        – RMS of the full signal
%     thd              – Total Harmonic Distortion (%) — uses toolbox if available
%     fft_spectrum     – one-sided magnitude spectrum, truncated to 500 bins

    Fs = 10000;
    signal = signal(:);          % force column vector
    N = length(signal);

    %% --- FFT ---
    Y  = fft(signal);
    P2 = abs(Y / N);
    P1 = P2(1 : floor(N/2) + 1);
    P1(2 : end-1) = 2 * P1(2 : end-1);
    f  = Fs * (0 : floor(N/2)) / N;

    %% --- Fundamental magnitude (50 Hz) ---
    [~, idx50] = min(abs(f - 50));
    features.fundamental_mag = P1(idx50);

    %% --- RMS ---
    features.rms_value = sqrt(mean(signal .^ 2));

    %% --- THD (with fallback if Signal Processing Toolbox is absent) ---
    try
        % thd() returns dBc; convert to percentage
        thd_dBc = thd(signal, Fs, 5);
        features.thd = 100 * 10 ^ (thd_dBc / 20);
    catch
        % Manual THD: ratio of harmonic RMS to fundamental
        harm_freqs  = [150, 250, 350, 450, 550];  % 3rd–11th odd harmonics
        harm_mags   = zeros(1, numel(harm_freqs));
        for k = 1 : numel(harm_freqs)
            [~, hi] = min(abs(f - harm_freqs(k)));
            harm_mags(k) = P1(hi);
        end
        if features.fundamental_mag > 0
            features.thd = (sqrt(sum(harm_mags .^ 2)) / features.fundamental_mag) * 100;
        else
            features.thd = 0;
        end
    end

    %% --- Truncated spectrum (first 500 bins) ---
    features.fft_spectrum = P1(1 : min(500, length(P1)));
end
