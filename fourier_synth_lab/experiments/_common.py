"""Utilidades comunes de los experimentos."""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})


def out(name: str) -> str:
    return os.path.join(RESULTS, name)


def save_wav(name: str, x, fs: int, peak: float = 0.8):
    x = np.asarray(x, dtype=float)
    m = np.max(np.abs(x))
    if m > 0:
        x = x / m * peak
    wavfile.write(out(name), int(fs), (x * 32767).astype(np.int16))


def load_wav(path: str):
    """Lee un WAV, lo convierte a float en [-1, 1] y a un solo canal. Devuelve (x, fs)."""
    fs, x = wavfile.read(path)
    if x.dtype == np.uint8:
        x = (x.astype(float) - 128.0) / 128.0
    elif np.issubdtype(x.dtype, np.integer):
        x = x.astype(float) / np.iinfo(x.dtype).max
    else:
        x = x.astype(float)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, fs


def make_demo_voice(fs: int = 22050, dur: float = 2.0, seed: int = 0):
    """Señal tipo voz sintética (solo para demostración si no se da un WAV propio)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * dur)) / fs
    f0 = 120 + 25 * np.sin(2 * np.pi * 0.7 * t) + 3 * np.sin(2 * np.pi * 5.5 * t)   # glissando + vibrato
    phase = 2 * np.pi * np.cumsum(f0) / fs
    x = np.zeros_like(t)
    for h in range(1, 41):
        fh = h * f0
        formant = (np.exp(-0.5 * ((fh - 700) / 120) ** 2) + 0.6 * np.exp(-0.5 * ((fh - 1250) / 180) ** 2)
                   + 0.3 * np.exp(-0.5 * ((fh - 2600) / 250) ** 2) + 0.02)
        x += formant / h**0.5 * np.sin(h * phase) * (fh < fs / 2)
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 1.5 * t - 1.0) ** 2
    x = x * env + 0.003 * rng.standard_normal(len(t))
    return 0.8 * x / np.max(np.abs(x))

