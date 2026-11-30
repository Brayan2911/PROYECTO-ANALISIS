"""Interfaz gráfica (PySide6 + PyQtGraph).

La GUI solo lee muestras del búfer circular del motor (las mismas que se envían al audio) y
modifica parámetros del banco de osciladores; ni la FFT ni el dibujo corren en el hilo de audio.
"""
import sys

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from . import analysis as an
from . import reconstruction as rec
from .engine import SynthEngine
from .waveforms import LABELS, WAVEFORMS

N_OSC = 16
SAMPLE_RATES = [8000, 16000, 22050, 44100, 48000]
BLOCK_SIZES = [512, 1024, 2048, 4096, 8192, 16384]
PRESET_PEAK = 0.5
HORIZONTAL = QtCore.Qt.Orientation.Horizontal


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Fourier Synth Lab")
        self.resize(1400, 860)
        self.engine = SynthEngine(fs=48000, block_size=512, n_osc=N_OSC, f0=440.0, volume=0.2)
        self.engine.bank.set_preset("sinusoidal", peak=PRESET_PEAK, n_terms=8)
        self.engine.bank.set_active_count(8)
        self.engine.bank.reset()
        self._captured = None
        self._build_ui()
        self._sync_osc_widgets()
        self.engine.start()
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(40)                    # ~25 Hz de actualización gráfica
        self.timer.timeout.connect(self.refresh)
        self.timer.start()

    # ================================================================== construcción de la UI
    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QHBoxLayout(central)
        left = QtWidgets.QVBoxLayout()
        root.addLayout(left, 0)
        left.addWidget(self._build_general())
        left.addWidget(self._build_analysis_panel())
        left.addWidget(self._build_osc_panel(), 1)
        self.tabs = QtWidgets.QTabWidget()
        root.addWidget(self.tabs, 1)
        self.tabs.addTab(self._build_monitor_tab(), "Síntesis y análisis")
        self.tabs.addTab(self._build_recon_tab(), "Reconstrucción (IDFT)")

    def _build_general(self):
        box = QtWidgets.QGroupBox("Configuración general")
        form = QtWidgets.QFormLayout(box)
        self.btn_play = QtWidgets.QPushButton("▶ Reproducir")
        self.btn_play.setCheckable(True)
        self.btn_play.toggled.connect(self._on_play)
        form.addRow(self.btn_play)

        self.spin_f0 = QtWidgets.QDoubleSpinBox()
        self.spin_f0.setRange(20.0, 12000.0)
        self.spin_f0.setDecimals(2)
        self.spin_f0.setSuffix(" Hz")
        self.spin_f0.setValue(440.0)
        self.spin_f0.valueChanged.connect(self._on_f0)
        form.addRow("Frecuencia fundamental", self.spin_f0)

        self.sld_vol = QtWidgets.QSlider(HORIZONTAL)
        self.sld_vol.setRange(0, 100)
        self.sld_vol.setValue(20)                     # inicia con volumen reducido
        self.lbl_vol = QtWidgets.QLabel("20 %")
        self.sld_vol.valueChanged.connect(self._on_volume)
        form.addRow("Volumen", self._row(self.sld_vol, self.lbl_vol))

        self.sld_gain = QtWidgets.QSlider(HORIZONTAL)
        self.sld_gain.setRange(0, 200)
        self.sld_gain.setValue(100)
        self.lbl_gain = QtWidgets.QLabel("G = 1.00")
        self.sld_gain.valueChanged.connect(self._on_gain)
        form.addRow("Ganancia general", self._row(self.sld_gain, self.lbl_gain))

        self.cmb_wave = QtWidgets.QComboBox()
        self.cmb_wave.addItems([LABELS[w] for w in WAVEFORMS] + ["Personalizada"])
        self.cmb_wave.currentIndexChanged.connect(self._on_waveform)
        form.addRow("Forma de onda", self.cmb_wave)

        self.spin_active = QtWidgets.QSpinBox()
        self.spin_active.setRange(1, N_OSC)
        self.spin_active.setValue(8)
        self.spin_active.valueChanged.connect(self._on_active_count)
        form.addRow("Osciladores activos", self.spin_active)

        self.cmb_fs = QtWidgets.QComboBox()
        self.cmb_fs.addItems([str(f) for f in SAMPLE_RATES])
        self.cmb_fs.setCurrentText("48000")
        self.cmb_fs.currentTextChanged.connect(self._on_fs)
        form.addRow("Frecuencia de muestreo (Hz)", self.cmb_fs)

        self.chk_alias = QtWidgets.QCheckBox("Protección anti-aliasing (k·f0 < fs/2)")
        self.chk_alias.setChecked(True)
        self.chk_alias.toggled.connect(lambda on: self.engine.bank.set_alias_protection(on))
        form.addRow(self.chk_alias)

        self.lbl_status = QtWidgets.QLabel("")
        self.lbl_status.setWordWrap(True)
        form.addRow(self.lbl_status)
        return box

    def _build_analysis_panel(self):
        box = QtWidgets.QGroupBox("Configuración del análisis")
        form = QtWidgets.QFormLayout(box)
        self.cmb_N = QtWidgets.QComboBox()
        self.cmb_N.addItems([str(n) for n in BLOCK_SIZES])
        self.cmb_N.setCurrentText("4096")
        form.addRow("Tamaño del bloque N", self.cmb_N)
        self.cmb_win = QtWidgets.QComboBox()
        self.cmb_win.addItems(list(an.WINDOWS))
        self.cmb_win.setCurrentText("hann")
        form.addRow("Ventana", self.cmb_win)
        self.cmb_scale = QtWidgets.QComboBox()
        self.cmb_scale.addItems(["Logarítmica (dB)", "Lineal"])
        form.addRow("Escala de magnitud", self.cmb_scale)
        self.spin_fmax = QtWidgets.QDoubleSpinBox()
        self.spin_fmax.setRange(100.0, 24000.0)
        self.spin_fmax.setValue(6000.0)
        self.spin_fmax.setSuffix(" Hz")
        form.addRow("Frecuencia máxima mostrada", self.spin_fmax)
        self.spin_span = QtWidgets.QDoubleSpinBox()
        self.spin_span.setRange(1.0, 100.0)
        self.spin_span.setValue(15.0)
        self.spin_span.setSuffix(" ms")
        form.addRow("Ventana temporal mostrada", self.spin_span)
        return box

    def _build_osc_panel(self):
        box = QtWidgets.QGroupBox("Osciladores (f_k = k·f0)")
        outer = QtWidgets.QVBoxLayout(box)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(inner)
        for c, h in enumerate(["On", "k / f (Hz)", "Amplitud", "", "Fase (°)", ""]):
            grid.addWidget(QtWidgets.QLabel(f"<b>{h}</b>"), 0, c)
        self.osc_chk, self.osc_freq = [], []
        self.osc_amp, self.osc_amp_lbl, self.osc_ph, self.osc_ph_lbl = [], [], [], []
        for k in range(N_OSC):
            chk = QtWidgets.QCheckBox(str(k + 1))
            chk.toggled.connect(lambda on, k=k: self._on_osc_enabled(k, on))
            lf = QtWidgets.QLabel("")
            sa = QtWidgets.QSlider(HORIZONTAL)
            sa.setRange(0, 1000)
            sa.setMinimumWidth(90)
            la = QtWidgets.QLabel("0.000")
            sa.valueChanged.connect(lambda v, k=k: self._on_osc_amp(k, v))
            sp = QtWidgets.QSlider(HORIZONTAL)
            sp.setRange(-180, 180)
            sp.setMinimumWidth(90)
            lp = QtWidgets.QLabel("0°")
            sp.valueChanged.connect(lambda v, k=k: self._on_osc_phase(k, v))
            for c, w in enumerate([chk, lf, sa, la, sp, lp]):
                grid.addWidget(w, k + 1, c)
            self.osc_chk.append(chk); self.osc_freq.append(lf)
            self.osc_amp.append(sa); self.osc_amp_lbl.append(la)
            self.osc_ph.append(sp); self.osc_ph_lbl.append(lp)
        scroll.setWidget(inner)
        outer.addWidget(scroll)
        return box

    def _build_monitor_tab(self):
        w = pg.GraphicsLayoutWidget()
        self.p_time = w.addPlot(row=0, col=0, title="Dominio del tiempo")
        self.p_time.setLabel("bottom", "Tiempo", units="ms")
        self.p_time.setLabel("left", "Amplitud")
        self.p_time.setYRange(-1.5, 1.5)
        self.p_time.showGrid(x=True, y=True, alpha=0.3)
        self.c_time = self.p_time.plot(pen=pg.mkPen("c", width=1.5))

        self.p_mag = w.addPlot(row=1, col=0, title="Espectro de magnitud")
        self.p_mag.setLabel("bottom", "Frecuencia", units="Hz")
        self.p_mag.showGrid(x=True, y=True, alpha=0.3)
        self.c_mag = self.p_mag.plot(pen=pg.mkPen("y", width=1.2))

        self.p_ph = w.addPlot(row=2, col=0, title="Espectro de fase (componentes con magnitud significativa)")
        self.p_ph.setLabel("bottom", "Frecuencia", units="Hz")
        self.p_ph.setLabel("left", "Fase", units="rad")
        self.p_ph.setYRange(-3.4, 3.4)
        self.p_ph.showGrid(x=True, y=True, alpha=0.3)
        self.c_ph = self.p_ph.plot(pen=None, symbol="o", symbolSize=5, symbolBrush="m")
        self.p_ph.setXLink(self.p_mag)

        container = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(container)
        lay.addWidget(w, 1)
        self.lbl_info = QtWidgets.QLabel("")
        self.lbl_info.setStyleSheet("font-family: monospace;")
        lay.addWidget(self.lbl_info)
        return container

    def _build_recon_tab(self):
        container = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(container)
        ctrl = QtWidgets.QFormLayout()
        self.btn_capture = QtWidgets.QPushButton("Capturar segmento actual (N = tamaño de análisis)")
        self.btn_capture.clicked.connect(self._capture)
        ctrl.addRow(self.btn_capture)
        self.sld_frac = QtWidgets.QSlider(HORIZONTAL)
        self.sld_frac.setRange(1, 100)
        self.sld_frac.setValue(100)
        self.lbl_frac = QtWidgets.QLabel("100 %")
        self.sld_frac.valueChanged.connect(self._update_recon)
        ctrl.addRow("Conservar % de mayores componentes", self._row(self.sld_frac, self.lbl_frac))
        self.cmb_band = QtWidgets.QComboBox()
        self.cmb_band.addItems(["Sin filtro de banda", "Conservar solo la banda [f1, f2]", "Eliminar la banda [f1, f2]"])
        self.cmb_band.currentIndexChanged.connect(self._update_recon)
        ctrl.addRow("Selección por banda", self.cmb_band)
        self.spin_f1 = QtWidgets.QDoubleSpinBox(); self.spin_f1.setRange(0, 24000); self.spin_f1.setValue(300)
        self.spin_f2 = QtWidgets.QDoubleSpinBox(); self.spin_f2.setRange(0, 24000); self.spin_f2.setValue(1500)
        for s in (self.spin_f1, self.spin_f2):
            s.setSuffix(" Hz"); s.valueChanged.connect(self._update_recon)
        ctrl.addRow("f1", self.spin_f1)
        ctrl.addRow("f2", self.spin_f2)
        self.lbl_err = QtWidgets.QLabel("Captura un segmento para comenzar.")
        self.lbl_err.setStyleSheet("font-family: monospace;")
        ctrl.addRow(self.lbl_err)
        lay.addLayout(ctrl)
        w = pg.GraphicsLayoutWidget()
        self.p_rt = w.addPlot(row=0, col=0, title="Original vs reconstruida (tiempo)")
        self.p_rt.setLabel("bottom", "Tiempo", units="ms"); self.p_rt.showGrid(x=True, y=True, alpha=0.3)
        self.p_rt.addLegend()
        self.c_orig = self.p_rt.plot(pen=pg.mkPen("c", width=1.5), name="original")
        self.c_rec = self.p_rt.plot(pen=pg.mkPen("r", width=1.2), name="reconstruida")
        self.p_rs = w.addPlot(row=1, col=0, title="Espectro de magnitud (dB, ventana rectangular)")
        self.p_rs.setLabel("bottom", "Frecuencia", units="Hz"); self.p_rs.showGrid(x=True, y=True, alpha=0.3)
        self.p_rs.setYRange(-120, 5)
        self.c_so = self.p_rs.plot(pen=pg.mkPen("c", width=1))
        self.c_sr = self.p_rs.plot(pen=pg.mkPen("r", width=1))
        lay.addWidget(w, 1)
        return container

    @staticmethod
    def _row(*widgets):
        w = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        for i, x in enumerate(widgets):
            h.addWidget(x, 1 if i == 0 else 0)
        return w

    # ================================================================== manejadores
    def _on_play(self, on):
        if on:
            self.engine.play()
            self.btn_play.setText("⏸ Pausa")
        else:
            self.engine.pause()
            self.btn_play.setText("▶ Reproducir")

    def _on_f0(self, v):
        self.engine.bank.set_f0(v)
        self._update_freq_labels()

    def _on_volume(self, v):
        self.engine.set_volume(v / 100.0)
        self.lbl_vol.setText(f"{v} %")

    def _on_gain(self, v):
        self.engine.bank.set_gain(v / 100.0)
        self.lbl_gain.setText(f"G = {v / 100:.2f}")

    def _apply_preset(self, idx):
        self.engine.bank.set_preset(WAVEFORMS[idx], peak=PRESET_PEAK, n_terms=self.spin_active.value())
        self._sync_osc_widgets()

    def _on_waveform(self, idx):
        if idx < len(WAVEFORMS):
            self._apply_preset(idx)

    def _on_active_count(self, m):
        self.engine.bank.set_active_count(m)
        idx = self.cmb_wave.currentIndex()
        if idx < len(WAVEFORMS):
            self._apply_preset(idx)
        else:
            self._sync_osc_widgets()

    def _on_fs(self, text):
        self.engine.set_fs(int(text))
        self.spin_fmax.setMaximum(int(text) / 2)
        self._update_freq_labels()

    def _set_custom(self):
        if self.cmb_wave.currentIndex() != len(WAVEFORMS):
            self.cmb_wave.blockSignals(True)
            self.cmb_wave.setCurrentIndex(len(WAVEFORMS))
            self.cmb_wave.blockSignals(False)

    def _on_osc_enabled(self, k, on):
        self.engine.bank.set_enabled(k, on)

    def _on_osc_amp(self, k, v):
        self.engine.bank.set_amp(k, v / 1000.0)
        self.osc_amp_lbl[k].setText(f"{v / 1000:.3f}")
        self._set_custom()

    def _on_osc_phase(self, k, deg):
        self.engine.bank.set_phase(k, np.deg2rad(deg))
        self.osc_ph_lbl[k].setText(f"{deg}°")
        self._set_custom()

    def _update_freq_labels(self):
        bank = self.engine.bank
        mask = bank.active_mask()
        for k in range(N_OSC):
            f = bank.freqs[k]
            txt = f"{k + 1}: {f:,.0f} Hz"
            if not mask[k] and bank.enabled[k]:
                txt += " (> Nyquist)"
            self.osc_freq[k].setText(txt)

    def _sync_osc_widgets(self):
        bank = self.engine.bank
        for k in range(N_OSC):
            for w in (self.osc_chk[k], self.osc_amp[k], self.osc_ph[k]):
                w.blockSignals(True)
            self.osc_chk[k].setChecked(bool(bank.enabled[k]))
            self.osc_amp[k].setValue(int(round(bank.amp[k] * 1000)))
            self.osc_amp_lbl[k].setText(f"{bank.amp[k]:.3f}")
            ph = (bank.phase[k] + np.pi) % (2 * np.pi) - np.pi
            self.osc_ph[k].setValue(int(round(np.rad2deg(ph))))
            self.osc_ph_lbl[k].setText(f"{int(round(np.rad2deg(ph)))}°")
            for w in (self.osc_chk[k], self.osc_amp[k], self.osc_ph[k]):
                w.blockSignals(False)
        self._update_freq_labels()

    # ================================================================== reconstrucción
    def _capture(self):
        N = int(self.cmb_N.currentText())
        self._captured = (self.engine.ring.latest(N), self.engine.fs)
        self._update_recon()

    def _update_recon(self, *_):
        frac = self.sld_frac.value() / 100.0
        self.lbl_frac.setText(f"{self.sld_frac.value()} %")
        if self._captured is None:
            return
        x, fs = self._captured
        N = len(x)
        X = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(N, 1 / fs)
        mask = rec.top_fraction_mask(X, frac)
        mode = self.cmb_band.currentIndex()
        if mode == 1:
            mask &= rec.band_mask(freqs, self.spin_f1.value(), self.spin_f2.value(), keep=True)
        elif mode == 2:
            mask &= rec.band_mask(freqs, self.spin_f1.value(), self.spin_f2.value(), keep=False)
        xh = rec.reconstruct(X, mask, N)
        L = min(N, 1024)
        t = np.arange(L) / fs * 1000
        self.c_orig.setData(t, x[:L])
        self.c_rec.setData(t, xh[:L])
        Xh = np.fft.rfft(xh)
        self.c_so.setData(freqs, an.magnitude_db(an.amplitude_from_dft(X, N, N)))
        self.c_sr.setData(freqs, an.magnitude_db(an.amplitude_from_dft(Xh, N, N)))
        s = rec.ser_db(x, xh)
        self.lbl_err.setText(f"Componentes: {int(mask.sum())}/{len(X)}   MSE = {rec.mse(x, xh):.3e}   "
                             f"SER = {'∞' if s == float('inf') else f'{s:.2f}'} dB")

    # ================================================================== refresco periódico
    def refresh(self):
        eng = self.engine
        fs = eng.fs
        N = int(self.cmb_N.currentText())
        sp = an.analyze(eng.ring.latest(N), fs, self.cmb_win.currentText())

        # --- osciloscopio con disparo en cruce ascendente por cero
        span = max(8, int(fs * self.spin_span.value() / 1000.0))
        seg = eng.ring.latest(span + 4096)
        cross = np.flatnonzero((seg[:-1] < 0) & (seg[1:] >= 0))
        cross = cross[cross <= len(seg) - span - 1]
        i0 = int(cross[0]) + 1 if cross.size else len(seg) - span
        self.c_time.setData(np.arange(span) / fs * 1000.0, seg[i0:i0 + span])

        # --- espectro
        fmax = min(self.spin_fmax.value(), fs / 2)
        sel = sp.freqs <= fmax
        if self.cmb_scale.currentIndex() == 0:
            self.c_mag.setData(sp.freqs[sel], an.magnitude_db(sp.amp[sel]))
            self.p_mag.setLabel("left", "Magnitud", units="dB")
            self.p_mag.setYRange(-120, 5)
        else:
            self.c_mag.setData(sp.freqs[sel], sp.amp[sel])
            self.p_mag.setLabel("left", "Magnitud (amplitud)")
            self.p_mag.setYRange(0, max(0.05, 1.1 * float(sp.amp.max())))
        self.p_mag.setXRange(0, fmax, padding=0)
        sig = sel & (sp.amp > sp.amp.max() * 1e-3) if sp.amp.max() > 0 else np.zeros_like(sel)
        self.c_ph.setData(sp.freqs[sig], sp.phase[sig])

        # --- fundamental y armónicos medidos sobre las muestras
        f0 = an.estimate_f0(sp) if sp.amp.max() > 1e-6 else None
        if f0:
            rows = an.measure_harmonics(sp, f0, 8)

            def fmt(k, fm, a):
                return f"k={k}: " + (f"{fm:.0f} Hz, A={a:.3f}" if np.isfinite(fm) else "—")

            txt = f"f0 estimada = {f0:.2f} Hz  (Δf = {sp.df:.2f} Hz)\n" + "  ".join(
                fmt(k, fm, a) for k, _, fm, a in rows[:4])
            if len(rows) > 4:
                txt += "\n" + "  ".join(fmt(k, fm, a) for k, _, fm, a in rows[4:8])
        else:
            txt = "Sin señal (pulsa Reproducir)"
        self.lbl_info.setText(txt)

        # --- estado
        bound = eng.bank.peak_bound()
        warn = "   ⚠ SATURACIÓN" if eng.clipping else ("   (ΣA·G > 1: riesgo de saturación)" if bound > 1 else "")
        modo = "audio" if eng.mode == "audio" else f"virtual (sin sonido: {eng.audio_error})"
        self.lbl_status.setText(f"Modo: {modo}\nΣ|A_k|·G = {bound:.2f}{warn}\nUnderflows: {eng.underflows}")

    def closeEvent(self, event):
        self.timer.stop()
        self.engine.stop()
        super().closeEvent(event)


def run():
    app = QtWidgets.QApplication(sys.argv)
    pg.setConfigOptions(antialias=True)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
