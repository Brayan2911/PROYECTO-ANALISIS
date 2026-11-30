"""Análisis espectral: DFT directa, FFT, ventanas, normalización, picos y armónicos."""
from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

WINDOWS = ("rectangular", "hann", "hamming", "blackman")


# ---------------------------------------------------------------------- transformadas
def dft_direct(x, chunk: int = 256) -> np.ndarray:
    """DFT por definición, X[m] = sum_n x[n] exp(-j 2 pi m n / N)  (ec. 27), O(N^2)."""
    x = np.asarray(x, dtype=complex)
    N = len(x)
    n = np.arange(N)
    X = np.empty(N, dtype=complex)
    for s in range(0, N, chunk):
        m = np.arange(s, min(s + chunk, N))
        W = np.exp(-2j * np.pi * (np.outer(m, n) % N) / N)
        X[m] = W @ x
    return X


def idft_direct(X, chunk: int = 256) -> np.ndarray:
    """IDFT por definición, x[n] = (1/N) sum_m X[m] exp(+j 2 pi m n / N)."""
    X = np.asarray(X, dtype=complex)
    N = len(X)
    m = np.arange(N)
    x = np.empty(N, dtype=complex)
    for s in range(0, N, chunk):
        n = np.arange(s, min(s + chunk, N))
        W = np.exp(2j * np.pi * (np.outer(n, m) % N) / N)
        x[n] = (W @ X) / N
    return x


def fft_radix2(x) -> np.ndarray:
    """FFT de Cooley-Tukey radix-2 (decimación en el tiempo), O(N log N); N potencia de 2."""
    x = np.asarray(x, dtype=complex)
    N = len(x)
    if N & (N - 1):
        raise ValueError("N debe ser potencia de 2")
    if N == 1:
        return x
    even = fft_radix2(x[0::2])
    odd = fft_radix2(x[1::2])
    t = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd
    return np.concatenate([even + t, even - t])


# ---------------------------------------------------------------------- ventanas
def make_window(name: str, N: int) -> np.ndarray:
    name = name.lower()
    n = np.arange(N)
    if name in ("rectangular", "rect"):
        return np.ones(N)
    if name == "hann":                                   # ec. 25
        return 0.5 * (1 - np.cos(2 * np.pi * n / (N - 1)))
    if name == "hamming":
        return 0.54 - 0.46 * np.cos(2 * np.pi * n / (N - 1))
    if name == "blackman":
        return 0.42 - 0.5 * np.cos(2 * np.pi * n / (N - 1)) + 0.08 * np.cos(4 * np.pi * n / (N - 1))
    raise ValueError(f"Ventana desconocida: {name}")


# ---------------------------------------------------------------------- espectro
@dataclass
class Spectrum:
    freqs: np.ndarray      # Hz, 0 ... fs/2
    X: np.ndarray          # DFT unilateral de x*w (compleja)
    amp: np.ndarray        # amplitud estimada de cada componente senoidal (ec. 28)
    phase: np.ndarray      # fase de X[m] (rad)
    fs: float
    N: int
    window: str

    @property
    def df(self) -> float:
        return self.fs / self.N


def amplitude_from_dft(X, wsum: float, N: int) -> np.ndarray:
    """Ec. 28: A[m] = 2|X[m]| / sum(w); sin el factor 2 en DC ni en Nyquist (N par)."""
    amp = 2.0 * np.abs(X) / wsum
    amp[0] /= 2.0
    if N % 2 == 0:
        amp[-1] /= 2.0
    return amp


def analyze(x, fs: float, window: str = "hann") -> Spectrum:
    x = np.asarray(x, dtype=float)
    N = len(x)
    w = make_window(window, N)
    X = np.fft.rfft(x * w)
    return Spectrum(
        freqs=np.fft.rfftfreq(N, d=1.0 / fs),
        X=X,
        amp=amplitude_from_dft(X, w.sum(), N),
        phase=np.angle(X),
        fs=float(fs),
        N=N,
        window=window,
    )


def magnitude_db(amp, ref: float = 1.0, eps: float = 1e-12) -> np.ndarray:
    """Ec. 30: 20 log10( max(A, eps) / A_ref )."""
    return 20.0 * np.log10(np.maximum(amp, eps) / ref)


# ---------------------------------------------------------------------- picos
def _parabolic(amp, i):
    """Interpolación parabólica en escala logarítmica alrededor del bin i."""
    a, b, c = np.log(np.maximum(amp[i - 1:i + 2], 1e-15))
    den = a - 2 * b + c
    p = 0.0 if den == 0 else 0.5 * (a - c) / den
    return i + p, float(np.exp(b - 0.25 * (a - c) * p))


def find_spectral_peaks(sp: Spectrum, rel_db: float = -40.0):
    """Picos locales con amplitud >= max * 10^(rel_db/20). Devuelve (freqs_Hz, amplitudes)."""
    if sp.amp.max() <= 0:
        return np.array([]), np.array([])
    idx, _ = find_peaks(sp.amp, height=sp.amp.max() * 10 ** (rel_db / 20))
    fs_, as_ = [], []
    for i in idx:
        if 0 < i < len(sp.amp) - 1:
            pos, a = _parabolic(sp.amp, i)
            fs_.append(pos * sp.df)
            as_.append(a)
    return np.array(fs_), np.array(as_)


def estimate_f0(sp: Spectrum, rel_db: float = -40.0, kmax: int = 32):
    """Frecuencia fundamental: el candidato (entre los picos) que explica más energía armónica.

    Limitación: si la fundamental está ausente (amplitud 0) se obtiene la menor componente presente.
    """
    pf, pa = find_spectral_peaks(sp, rel_db)
    best, best_s = None, -1.0
    for c in pf:
        if c < 1.5 * sp.df:
            continue
        s, k = 0.0, 1
        while k * c < sp.fs / 2 and k <= kmax:
            d = np.abs(pf - k * c)
            j = int(np.argmin(d))
            if d[j] <= max(2 * sp.df, 0.005 * k * c):
                s += pa[j]
            k += 1
        if s > best_s * (1 + 1e-9):
            best, best_s = float(c), s
    return best


def measure_harmonics(sp: Spectrum, f0: float, kmax: int = 8):
    """Para k=1..kmax (con k*f0 < fs/2) mide frecuencia y amplitud cerca de k*f0.

    Devuelve lista de (k, f_teórica, f_medida, amplitud_medida)."""
    rows = []
    for k in range(1, kmax + 1):
        ft = k * f0
        if ft >= sp.fs / 2:
            break
        i0 = int(round(ft / sp.df))
        lo, hi = max(i0 - 2, 1), min(i0 + 3, len(sp.amp) - 1)
        i = lo + int(np.argmax(sp.amp[lo:hi]))
        if 0 < i < len(sp.amp) - 1:
            pos, a = _parabolic(sp.amp, i)
            fm = pos * sp.df
        else:
            a, fm = float(sp.amp[i]), i * sp.df
        if a < 1e-4:                      # componente ausente: no hay frecuencia que medir
            fm = float("nan")
        rows.append((k, ft, fm, a))
    return rows
