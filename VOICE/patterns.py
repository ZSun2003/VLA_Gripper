"""User-specific acoustic exemplars for short book requests, with timing and pitch contours."""

import numpy as np
from scipy.fft import dct
from .audio_io import RATE


def pattern(x):
    # 40 ms windows every 20 ms with mel-spaced bands and relative fundamental frequency.
    frames = np.lib.stride_tricks.sliding_window_view(np.asarray(x, dtype=np.float32), 640)[::320]
    frames = frames - frames.mean(axis=1, keepdims=True)
    power = (frames**2).mean(1)
    good = np.flatnonzero(power > max(np.percentile(power, 95) * 0.007, np.percentile(power, 10) * 4))
    if len(good) < 10:
        return []
    frames = frames[good]
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(640), n=2048)) ** 2
    corr = np.fft.irfft(spectrum, n=2048).real[:, :245]
    corr /= np.maximum(corr[:, :1], 1e-10)
    lag = corr[:, 40:230].argmax(axis=1) + 40
    voiced = corr[np.arange(len(lag)), lag] > 0.33
    pitch = np.zeros(len(lag))
    if voiced.any():
        f = np.log2(RATE / lag[voiced])
        pitch[voiced] = np.clip(f - np.median(f), -0.75, 0.75)
    edges = np.rint((np.geomspace(770, 8100, 32) - 700) * 2048 / RATE).astype(int)
    bands = np.stack([spectrum[:, a:b].mean(1) for a, b in zip(edges, edges[1:])], axis=1)
    cepstra = dct(np.log(np.maximum(bands, 1e-12)), type=2, norm="ortho", axis=1)[:, 1:15]
    cepstra -= cepstra.mean(0)
    cepstra /= np.maximum(np.linalg.norm(cepstra, axis=1, keepdims=True), 1e-7)
    descriptor = np.column_stack([cepstra, 0.55 * pitch, 0.22 * voiced])
    return np.rint(descriptor[::2] * 100).astype(np.int16).tolist()


def distance(first, second):
    # Endpoint-constrained dynamic time warping. No transcript or command is generated here.
    n, m = len(first), len(second)
    if not min(n, m) or min(n, m) / max(n, m) < 0.6:
        return float("inf")
    a, b = np.array(first) / 100, np.array(second) / 100
    cost = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)
    prev = np.full(m + 1, np.inf)
    prev[0] = 0
    for i in range(n):
        row = np.full(m + 1, np.inf)
        for j in range(m):
            row[j + 1] = cost[i, j] + min(prev[j], prev[j + 1] + 0.045, row[j] + 0.045)
        prev = row
    return float(prev[m] / max(m, n))
