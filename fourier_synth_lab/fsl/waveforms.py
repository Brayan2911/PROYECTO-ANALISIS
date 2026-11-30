"""Coeficientes de Fourier de las formas de onda obligatorias (sección 8 del proyecto).

Convención: x(t) = sum_k c_k sin(k w0 t).  Un coeficiente negativo se implementa
con amplitud positiva y fase de pi radianes (sección 8.5).
"""
import numpy as np

WAVEFORMS = ("sinusoidal", "cuadrada", "triangular", "diente_de_sierra")
LABELS = {
    "sinusoidal": "Sinusoidal",
    "cuadrada": "Cuadrada",
    "triangular": "Triangular",
    "diente_de_sierra": "Diente de sierra",
}

# Factores de escala de las series (ecuaciones 1, 4, 6 y 8)
SCALE = {
    "sinusoidal": 1.0,
    "cuadrada": 4.0 / np.pi,
    "triangular": 8.0 / np.pi**2,
    "diente_de_sierra": 2.0 / np.pi,
}


def relative_coeffs(name: str, n_terms: int) -> np.ndarray:
    """Coeficientes normalizados respecto a la fundamental (Tabla 1)."""
    k = np.arange(1, n_terms + 1)
    if name == "sinusoidal":
        c = np.zeros(n_terms)
        c[0] = 1.0
    elif name == "cuadrada":
        c = np.where(k % 2 == 1, 1.0 / k, 0.0)
    elif name == "triangular":
        sign = np.where(((k - 1) // 2) % 2 == 0, 1.0, -1.0)
        c = np.where(k % 2 == 1, sign / k**2, 0.0)
    elif name == "diente_de_sierra":
        c = np.where(k % 2 == 1, 1.0, -1.0) / k
    else:
        raise ValueError(f"Forma de onda desconocida: {name}")
    return c


def absolute_coeffs(name: str, A: float = 1.0, n_terms: int = 8) -> np.ndarray:
    """Coeficientes con signo y con el factor de escala de la serie (A = amplitud de la onda)."""
    return A * SCALE[name] * relative_coeffs(name, n_terms)


def to_amp_phase(c: np.ndarray):
    """Coeficientes con signo -> (amplitudes >= 0, fases en rad)."""
    c = np.asarray(c, dtype=float)
    return np.abs(c), np.where(c < 0, np.pi, 0.0)


def one_period_peak(amps, phases, n_samples: int = 4096) -> float:
    """Valor pico de un periodo de la señal sum_k a_k sin(k w t + phi_k) (incluye el efecto Gibbs)."""
    amps = np.asarray(amps)
    phases = np.asarray(phases)
    t = np.arange(n_samples) / n_samples
    k = np.arange(1, len(amps) + 1)[:, None]
    x = (amps[:, None] * np.sin(2 * np.pi * k * t[None, :] + phases[:, None])).sum(axis=0)
    return float(np.max(np.abs(x)))


def preset(name: str, n_terms: int, A: float = 1.0, peak: float | None = None):
    """Devuelve (amplitudes, fases) de la forma de onda con n_terms armónicos.

    Si se indica `peak`, la señal se escala una sola vez para que su valor pico sea `peak`
    (no es una normalización por bloque: es una constante fija del preset).
    """
    amps, phases = to_amp_phase(absolute_coeffs(name, A, n_terms))
    if peak is not None:
        p = one_period_peak(amps, phases)
        if p > 0:
            amps = amps * (peak / p)
    return amps, phases
