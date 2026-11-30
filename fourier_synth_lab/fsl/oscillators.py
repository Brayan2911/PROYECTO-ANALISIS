"""Banco de osciladores sinusoidales con acumulador de fase (sección 9.3) y motor de síntesis aditiva.

    theta_k[n+1] = (theta_k[n] + 2*pi*f_k/fs) mod 2*pi          (ec. 12)
    x_k[n]       = A_k * sin(theta_k[n] + phi_k)                (ec. 13)
    y[n]         = G * sum_k x_k[n]                             (ec. 19)

El estado (theta_k) se conserva entre bloques, y las amplitudes, fases y la ganancia se
interpolan linealmente dentro de cada bloque para evitar clics al mover los controles.
"""
import threading

import numpy as np

TWO_PI = 2.0 * np.pi


def _wrap(a):
    """Envuelve ángulos al intervalo [-pi, pi)."""
    return (a + np.pi) % TWO_PI - np.pi


class OscillatorBank:
    def __init__(self, fs: float = 48000.0, n_osc: int = 16, f0: float = 440.0):
        self.fs = float(fs)
        self.K = int(n_osc)
        self.f0 = float(f0)
        self.ratios = np.arange(1, self.K + 1, dtype=float)   # f_k = k * f0 (ec. 15)
        self.amp = np.zeros(self.K)
        self.phase = np.zeros(self.K)
        self.enabled = np.ones(self.K, dtype=bool)
        self.gain = 1.0
        self.alias_protection = True
        self._lock = threading.RLock()
        self._theta = np.zeros(self.K)
        self._amp_cur = np.zeros(self.K)
        self._phi_cur = np.zeros(self.K)
        self._gain_cur = 1.0
        self.set_preset("sinusoidal", peak=0.5)
        self.reset()

    # ------------------------------------------------------------------ parámetros
    @property
    def freqs(self) -> np.ndarray:
        return self.f0 * self.ratios

    def active_mask(self) -> np.ndarray:
        """Osciladores que realmente suenan: activos y (si hay protección) por debajo de Nyquist (ec. 14)."""
        m = self.enabled.copy()
        if self.alias_protection:
            m &= self.freqs < self.fs / 2
        return m

    def peak_bound(self) -> float:
        """Cota sum |A_k| * G (condición suficiente de no saturación, ec. 18)."""
        with self._lock:
            return float(np.sum(self.amp * self.active_mask()) * self.gain)

    def set_f0(self, f0):
        with self._lock:
            self.f0 = float(f0)

    def set_amp(self, k, a):
        with self._lock:
            self.amp[k] = max(0.0, float(a))

    def set_phase(self, k, phi):
        with self._lock:
            self.phase[k] = float(phi)

    def set_enabled(self, k, on):
        with self._lock:
            self.enabled[k] = bool(on)

    def set_active_count(self, m):
        with self._lock:
            self.enabled[:] = np.arange(self.K) < int(m)

    def set_gain(self, g):
        with self._lock:
            self.gain = float(g)

    def set_alias_protection(self, on):
        with self._lock:
            self.alias_protection = bool(on)

    def set_preset(self, name, peak=0.5, n_terms=None, A=1.0):
        from .waveforms import preset
        n = self.K if n_terms is None else min(int(n_terms), self.K)
        amps, phases = preset(name, n, A=A, peak=peak)
        with self._lock:
            self.amp[:] = 0.0
            self.phase[:] = 0.0
            self.amp[:n] = amps
            self.phase[:n] = phases

    # ------------------------------------------------------------------ estado
    def reset(self):
        """Fase inicial cero y salto directo a los valores objetivo (sin rampa de entrada)."""
        with self._lock:
            self._theta[:] = 0.0
            self._amp_cur = self.amp * self.active_mask()
            self._phi_cur = _wrap(self.phase.copy())
            self._gain_cur = self.gain

    # ------------------------------------------------------------------ generación
    def generate(self, B: int) -> np.ndarray:
        """Genera el siguiente bloque de B muestras (float64) conservando la fase."""
        with self._lock:
            f = self.freqs
            a_end = self.amp * self.active_mask()
            a0 = self._amp_cur
            p0 = self._phi_cur
            p_end = p0 + _wrap(self.phase - p0)          # camino más corto entre fases
            g0, g1 = self._gain_cur, self.gain
            n = np.arange(B)
            r = n / B
            y = np.zeros(B)
            used = np.flatnonzero((a0 > 0) | (a_end > 0))
            if used.size:
                w = TWO_PI * f[used] / self.fs
                th = self._theta[used, None] + w[:, None] * n[None, :]
                ph = p0[used, None] + (p_end - p0)[used, None] * r[None, :]
                am = a0[used, None] + (a_end - a0)[used, None] * r[None, :]
                y = (am * np.sin(th + ph)).sum(axis=0)
            y *= g0 + (g1 - g0) * r
            # Todos los acumuladores avanzan siempre: así theta_k = k*theta_1 se conserva
            self._theta = np.mod(self._theta + TWO_PI * f * B / self.fs, TWO_PI)
            self._amp_cur = a_end
            self._phi_cur = _wrap(p_end)
            self._gain_cur = g1
            return y


def render(bank: OscillatorBank, n_samples: int, block: int = 512, reset: bool = True) -> np.ndarray:
    """Síntesis fuera de línea: concatena bloques (útil para experimentos y pruebas)."""
    if reset:
        bank.reset()
    out = []
    done = 0
    while done < n_samples:
        b = min(block, n_samples - done)
        out.append(bank.generate(b))
        done += b
    return np.concatenate(out)
