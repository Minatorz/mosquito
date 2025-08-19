from __future__ import division
import numpy as np
from matplotlib import pyplot as plt
import scipy.io.wavfile
import os
from scipy import signal
from scipy.signal import find_peaks

# Normalize Signal
def normalized_signal(wav_path):
    fs, x = scipy.io.wavfile.read(wav_path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = x / np.max(np.abs(x))
    X = 10 * np.log10(signal.welch(x, fs=fs, window='hann', nperseg=256, noverlap=128+64)[1])
    return fs, x, X

# Time Series
def plot_time_series_signal(wav_path, output):
    fs, x, X = normalized_signal(wav_path)
    plt.figure(figsize=(10, 8))
    plt.plot(np.linspace(0, len(x) / fs, len(x)), x)
    plt.autoscale(enable=True, axis='x', tight=True)
    plt.xlabel('Time (s)')
    plt.title('Wingbeat Recording (Time Series)')
    plt.savefig(f"{output}_time_series.png", dpi=300)
    plt.close()

# FFT
def plot_fft_signal(wav_path, output, min_freq=100, min_prominence=0.2):
    fs, x, X = normalized_signal(wav_path)
    n = len(x)
    freqs = np.fft.rfftfreq(n, d=1/fs)
    fft_magnitude = np.abs(np.fft.rfft(x))
    fft_magnitude = fft_magnitude / np.max(fft_magnitude)  # Normalize
    
    # Find peaks on the normalized FFT magnitude data
    peaks, properties = find_peaks(fft_magnitude, prominence=min_prominence)
    
    if len(peaks) == 0:
        f1_freq = None
        f1_val = None
    else:
        # Only consider peaks above min_freq
        valid_peaks = [idx for idx in peaks if freqs[idx] > min_freq]
        if len(valid_peaks) > 1:
            # Sort valid peaks by frequency
            valid_peaks_sorted = sorted(valid_peaks, key=lambda idx: freqs[idx])
            
            f1_idx = valid_peaks_sorted[0]  # Take the first valid peak
            f1_freq = freqs[f1_idx]
            f1_val = fft_magnitude[f1_idx]
        else:
            f1_freq = None
            f1_val = None

    plt.figure(figsize=(10, 8))
    plt.plot(freqs, fft_magnitude, linewidth=1)
    if f1_freq is not None:
        plt.scatter(f1_freq, f1_val, color='red', s=60, 
                    label=f'({f1_freq:.1f} Hz, {f1_val:.1f} dB)')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Intensity (a. u.)')
    plt.title('Wingbeat Recording (FFT)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{output}_fft.png", dpi=300)
    plt.close()

# Welch Power Spectral Density
def plot_psd_signal(wav_path, output, min_freq=100, min_prominence=5):
    fs, x, X = normalized_signal(wav_path)
    freqs = np.linspace(0, fs/2, len(X))
    peaks, properties = find_peaks(X, prominence=min_prominence)
    if len(peaks) == 0:
        f1_freq = None
        f1_val = None
    else:
        # Only consider peaks above min_freq
        valid_peaks = [idx for idx in peaks if freqs[idx] > min_freq]
        if len(valid_peaks) > 1:
            # Sort valid peaks by frequency
            valid_peaks_sorted = sorted(valid_peaks, key=lambda idx: freqs[idx])
            f1_idx = valid_peaks_sorted[0]  # Second peak by frequency
            f1_freq = freqs[f1_idx]
            f1_val = X[f1_idx]
        else:
            f1_freq = None
            f1_val = None

    plt.figure(figsize=(10,8))
    plt.plot(freqs, X)
    if f1_freq is not None:
        plt.scatter(f1_freq, f1_val, color='red', s=60, label=f'({f1_freq:.1f} Hz, {f1_val:.1f} dB)')
    plt.xlabel('frequency [Hz]')
    plt.ylabel('PSD [dB]')
    plt.grid(True)
    plt.title('Wingbeat Recording (Welch PSD)')
    plt.legend()
    plt.savefig(f"{output}_psd.png", dpi=300)
    plt.close()

# Female Ae. Aegypti
# source = '/home/mntr/mosquito/data/WINGBEATS/Ae. aegypti/D_17_02_12_16_43_41/F170212_164341_140_G_050.wav'
# output = "/home/mntr/mosquito/pre-process/mosquito_file_analysis/aegypti/female/f_aegypti"

# Male Ae. Aegypti
# source = '/home/mntr/mosquito/data/WINGBEATS/Ae. aegypti/D_16_12_12_19_57_52/F161212_195752_000_G_050.wav'
# output = "/home/mntr/mosquito/pre-process/mosquito_file_analysis/aegypti/male/m_aegypti"

# Female Ae. Albopictus
# source = 'data/WINGBEATS/Ae. albopictus/D_17_01_02_18_26_35/F170102_182634_064_G_050.wav'
# output = "pre-process/mosquito_file_analysis/albopictus/female/f_albopictus"

# Male Ae. Albopictus
# source = 'data/WINGBEATS/Ae. albopictus/D_17_03_01_19_28_53/F170301_192853_248_G_050_T_25.9_H_55.5.wav'
# output = "pre-process/mosquito_file_analysis/albopictus/male/m_albopictus"

# Female An. Arabiensis
# source = 'data/WINGBEATS/An. arabiensis/D_17_01_31_12_44_47/F170131_124642_238_G_050.wav'
# output = "pre-process/mosquito_file_analysis/arabiensis/female/f_arabiensis"

# Male An. Arabiensis
# source = 'data/WINGBEATS/An. arabiensis/D_17_03_15_10_59_14/F170315_110145_174_G_050_T_26.6_H_78.0.wav'
# output = "pre-process/mosquito_file_analysis/arabiensis/male/m_arabiensis"

# Female An. Gambiae
# source = 'data/WINGBEATS/An. gambiae/Anopheles gambiae_15d-17d/D_17_01_09_15_54_18/F170109_155418_245_G_050.wav'
# output = "pre-process/mosquito_file_analysis/gambiae/female/f_gambiae"

# Male An. Gambiae
source = 'data/WINGBEATS/An. gambiae/Anopheles gambiae_15d-17d/D_17_01_10_13_14_06/F170110_131427_177_G_050.wav'
output = "pre-process/mosquito_file_analysis/gambiae/male/m_gambiae"

plot_fft_signal(source, output)
plot_psd_signal(source, output)
plot_time_series_signal(source, output)