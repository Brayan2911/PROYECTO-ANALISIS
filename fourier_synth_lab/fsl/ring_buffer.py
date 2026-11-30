"""Búfer circular de muestras compartido entre el motor de audio y los módulos de visualización."""
import threading

import numpy as np


class RingBuffer:
    def __init__(self, capacity: int = 65536):
        self.capacity = int(capacity)
        self._buf = np.zeros(self.capacity, dtype=np.float32)
        self._pos = 0          # siguiente posición de escritura
        self._count = 0        # muestras válidas
        self._lock = threading.Lock()

    def write(self, block) -> None:
        block = np.asarray(block, dtype=np.float32)
        n = len(block)
        with self._lock:
            if n >= self.capacity:
                self._buf[:] = block[-self.capacity:]
                self._pos = 0
            else:
                end = self._pos + n
                if end <= self.capacity:
                    self._buf[self._pos:end] = block
                else:
                    k = self.capacity - self._pos
                    self._buf[self._pos:] = block[:k]
                    self._buf[:n - k] = block[k:]
                self._pos = end % self.capacity
            self._count = min(self._count + n, self.capacity)

    def latest(self, n: int) -> np.ndarray:
        """Últimas n muestras en orden cronológico (rellena con ceros al inicio si aún no hay suficientes)."""
        n = min(int(n), self.capacity)
        with self._lock:
            idx = (self._pos - n + np.arange(n)) % self.capacity
            out = self._buf[idx].copy()
            missing = max(0, n - self._count)
        if missing:
            out[:missing] = 0.0
        return out.astype(np.float64)

    def clear(self) -> None:
        with self._lock:
            self._buf[:] = 0
            self._pos = 0
            self._count = 0
