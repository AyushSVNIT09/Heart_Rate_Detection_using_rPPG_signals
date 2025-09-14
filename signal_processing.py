import numpy as np
from scipy import signal

class SignalProcessor:
    def extract_green(self, rois):
        green_vals = [np.mean(roi['image'][:, :, 1]) for roi in rois]
        return np.mean(green_vals)

    def preprocess(self, data, times):
        # Detrend to remove slow changes
        detrended = signal.detrend(data)

        # Interpolate to ensure periodicity
        even_times = np.linspace(times[0], times[-1], len(data))
        interpolated = np.interp(even_times, times, detrended)
        interpolated *= np.hamming(len(data))  # Apply Hamming window

        # Normalize
        normalized = interpolated / np.linalg.norm(interpolated)
        return normalized

    def compute_fft(self, data, fps):
        L = len(data)
        raw_fft = np.fft.rfft(data * 30)
        power = np.abs(raw_fft) ** 2
        freqs = 60 * (fps / L) * np.arange(L // 2 + 1)
        idx = (freqs > 50) & (freqs < 180)
        return power[idx], freqs[idx]