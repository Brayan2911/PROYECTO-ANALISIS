"""Motor de audio: genera bloques con el banco de osciladores y los entrega al dispositivo de audio.

Los mismos bloques se escriben en el búfer circular, que es la única fuente de muestras para el
osciloscopio y el analizador espectral (reproducción, análisis y visualización usan la misma señal).

Si `sounddevice`/PortAudio no está disponible (o no hay dispositivo), el motor funciona en modo
"virtual": un hilo genera los bloques a ritmo de tiempo real sin reproducirlos.
"""
import threading
import time

import numpy as np

from .oscillators import OscillatorBank
from .ring_buffer import RingBuffer


class SynthEngine:
    def __init__(self, fs=48000, block_size=512, n_osc=16, f0=440.0, volume=0.2,
                 use_audio_device=True):
        self.fs = int(fs)
        self.block_size = int(block_size)
        self.n_osc = int(n_osc)
        self.use_audio_device = use_audio_device
        self.bank = OscillatorBank(self.fs, self.n_osc, f0)
        self.ring = RingBuffer(65536)
        self.volume = float(volume)          # volumen de salida (el nivel inicial es bajo)
        self.playing = False
        self.mode = "detenido"               # "audio" | "virtual" | "detenido"
        self.audio_error = None
        self.clipping = False
        self.underflows = 0
        self._out_gain = 0.0
        self._stream = None
        self._thread = None
        self._stop_evt = threading.Event()

    # ---------------------------------------------------------------- bloque de audio
    def _fill(self, n: int) -> np.ndarray:
        """Produce n muestras de salida (float32). Se ejecuta en el hilo de audio: sin gráficos ni FFT."""
        target = self.volume if self.playing else 0.0
        if not self.playing and self._out_gain <= 1e-9:
            self._out_gain = 0.0
            return np.zeros(n, dtype=np.float32)
        y = self.bank.generate(n)                    # y = G * sum_k x_k
        self.ring.write(y)
        ramp = self._out_gain + (target - self._out_gain) * (np.arange(n) / n)
        out = y * ramp
        self.clipping = bool(np.max(np.abs(out)) > 1.0)
        self._out_gain = target
        return np.clip(out, -1.0, 1.0).astype(np.float32)

    def _audio_callback(self, outdata, frames, time_info, status):
        if status:
            self.underflows += 1
        outdata[:, 0] = self._fill(frames)

    def _virtual_loop(self):
        t_next = time.perf_counter()
        while not self._stop_evt.is_set():
            self._fill(self.block_size)
            t_next += self.block_size / self.fs
            dt = t_next - time.perf_counter()
            if dt > 0:
                time.sleep(dt)
            else:
                t_next = time.perf_counter()

    # ---------------------------------------------------------------- ciclo de vida
    def start(self):
        if self.mode != "detenido":
            return
        self._stop_evt.clear()
        self.audio_error = None
        if self.use_audio_device:
            try:
                import sounddevice as sd
                self._stream = sd.OutputStream(
                    samplerate=self.fs, blocksize=self.block_size, channels=1,
                    dtype="float32", callback=self._audio_callback)
                self._stream.start()
                self.mode = "audio"
                return
            except Exception as e:  # PortAudio ausente, sin dispositivo, etc.
                self.audio_error = f"{type(e).__name__}: {e}"
                self._stream = None
        self._thread = threading.Thread(target=self._virtual_loop, daemon=True)
        self._thread.start()
        self.mode = "virtual"

    def stop(self):
        self._stop_evt.set()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        self.mode = "detenido"
        self._out_gain = 0.0

    def play(self):
        self.playing = True

    def pause(self):
        self.playing = False

    def set_volume(self, v):
        self.volume = float(np.clip(v, 0.0, 1.0))

    def set_fs(self, fs):
        """Cambia la frecuencia de muestreo (reinicia el flujo de audio y conserva los parámetros)."""
        was_running = self.mode != "detenido"
        self.stop()
        old = self.bank
        self.fs = int(fs)
        self.bank = OscillatorBank(self.fs, self.n_osc, old.f0)
        self.bank.amp[:] = old.amp
        self.bank.phase[:] = old.phase
        self.bank.enabled[:] = old.enabled
        self.bank.gain = old.gain
        self.bank.alias_protection = old.alias_protection
        self.bank.reset()
        self.ring.clear()
        if was_running:
            self.start()
