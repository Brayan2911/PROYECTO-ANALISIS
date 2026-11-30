"""Reconstrucción mediante IDFT, selección de componentes y métricas de error."""
import numpy as np

from .analysis import idft_direct, dft_direct


def mse(x, xh) -> float:
    """Error cuadrático medio (ec. 35)."""
    x, xh = np.asarray(x), np.asarray(xh)
    return float(np.mean(np.abs(x - xh) ** 2))


def ser_db(x, xh) -> float:
    """Relación señal a error en dB (ec. 36). +inf si el error es exactamente cero."""
    x, xh = np.asarray(x), np.asarray(xh)
    err = float(np.sum(np.abs(x - xh) ** 2))
    if err == 0.0:
        return float("inf")
    return float(10 * np.log10(np.sum(np.abs(x) ** 2) / err))


def top_fraction_mask(X, fraction: float) -> np.ndarray:
    """Máscara (espectro unilateral rfft) con las ceil(fraction*len) componentes de mayor magnitud."""
    M = int(np.clip(np.ceil(fraction * len(X)), 1, len(X)))
    idx = np.argsort(-np.abs(X), kind="stable")[:M]
    mask = np.zeros(len(X), dtype=bool)
    mask[idx] = True
    return mask


def band_mask(freqs, f1: float, f2: float, keep: bool = True) -> np.ndarray:
    """Conserva (keep=True) o elimina (keep=False) las componentes con f1 <= f <= f2."""
    inside = (freqs >= f1) & (freqs <= f2)
    return inside if keep else ~inside


def reconstruct(X, mask, N: int) -> np.ndarray:
    """irfft conservando magnitud y fase de los coeficientes seleccionados (el resto = 0)."""
    return np.fft.irfft(np.where(mask, X, 0), n=N)


def reconstruct_twosided(x, fraction: float) -> np.ndarray:
    """Versión con DFT/IDFT bilaterales por definición, conservando la simetría X[N-m] = X*[m] (ec. 34).

    Se usa para validar el procedimiento con rfft/irfft (N pequeño: O(N^2))."""
    x = np.asarray(x, dtype=float)
    N = len(x)
    X = dft_direct(x)
    half = N // 2 + 1
    mask1 = top_fraction_mask(X[:half], fraction)          # bins 0 ... N/2
    mask = np.zeros(N, dtype=bool)
    mask[:half] = mask1
    for m in range(1, (N + 1) // 2):                       # pareja conjugada
        if mask1[m]:
            mask[N - m] = True
    return idft_direct(np.where(mask, X, 0)).real
