import time

import numpy as np
import pytest

from fsl import analysis as an
from fsl import reconstruction as rec
from fsl import waveforms as wf
from fsl.engine import SynthEngine
from fsl.oscillators import OscillatorBank, render
from fsl.ring_buffer import RingBuffer

FS = 48000


def test_tabla1_coeficientes_relativos():
    esperado = {
        "sinusoidal": [1, 0, 0, 0, 0, 0, 0, 0],
        "cuadrada": [1, 0, 1/3, 0, 1/5, 0, 1/7, 0],
        "triangular": [1, 0, -1/9, 0, 1/25, 0, -1/49, 0],
        "diente_de_sierra": [1, -1/2, 1/3, -1/4, 1/5, -1/6, 1/7, -1/8],
    }
    for name, c in esperado.items():
        assert np.allclose(wf.relative_coeffs(name, 8), c), name


def test_fase_pi_para_coeficientes_negativos():
    amps, ph = wf.to_amp_phase(wf.relative_coeffs("diente_de_sierra", 4))
    assert np.allclose(amps, [1, .5, 1/3, .25])
    assert np.allclose(ph, [0, np.pi, 0, np.pi])


def test_continuidad_de_fase_entre_bloques():
    b1 = OscillatorBank(FS, 16, 440.0)
    b1.set_preset("cuadrada", peak=0.5)
    b2 = OscillatorBank(FS, 16, 440.0)
    b2.set_preset("cuadrada", peak=0.5)
    x_bloques = render(b1, 8192, block=512)
    x_unico = render(b2, 8192, block=8192)
    assert np.max(np.abs(x_bloques - x_unico)) < 1e-9


def test_muestras_coinciden_con_modelo():
    bank = OscillatorBank(FS, 8, 440.0)
    bank.amp[:] = 0
    bank.amp[0], bank.amp[2] = 0.5, 0.2
    bank.phase[2] = 0.7
    bank.reset()
    x = render(bank, 1000, block=300)
    n = np.arange(1000)
    ref = 0.5*np.sin(2*np.pi*440*n/FS) + 0.2*np.sin(2*np.pi*1320*n/FS + 0.7)
    assert np.max(np.abs(x - ref)) < 1e-9


def test_proteccion_anti_aliasing():
    bank = OscillatorBank(FS, 16, 10000.0)
    m = bank.active_mask()
    assert list(m[:4]) == [True, True, False, False]     # 10k, 20k ok; 30k, 40k > 24k
    bank.set_alias_protection(False)
    assert bank.active_mask().all()


def test_dft_directa_vs_fft_e_idft():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(512)
    assert np.allclose(an.dft_direct(x), np.fft.fft(x))
    assert np.allclose(an.fft_radix2(x), np.fft.fft(x))
    assert np.allclose(an.idft_direct(an.dft_direct(x)).real, x)


def test_ventana_hann_y_rectangular():
    assert np.all(an.make_window("rectangular", 16) == 1)
    w = an.make_window("hann", 64)
    assert w[0] == 0 and abs(w[-1]) < 1e-12 and abs(w.max() - 1) < 0.01


def test_amplitud_alineada_rectangular():
    N = 4800                                   # 440 Hz cae exactamente en el bin 44
    n = np.arange(N)
    x = 0.37*np.sin(2*np.pi*440*n/FS + 0.3) + 0.1
    sp = an.analyze(x, FS, "rectangular")
    assert abs(sp.amp[44] - 0.37) < 1e-9
    assert abs(sp.amp[0] - 0.1) < 1e-9          # CC sin factor 2


def test_amplitud_no_alineada_hann_con_interpolacion():
    N = 4096
    n = np.arange(N)
    x = 0.5*np.sin(2*np.pi*440*n/FS)
    sp = an.analyze(x, FS, "hann")
    f0 = an.estimate_f0(sp)
    assert abs(f0 - 440) < 1.0
    (k, ft, fm, a), = an.measure_harmonics(sp, 440, 1)
    assert abs(a - 0.5) < 0.02 and abs(fm - 440) < 1.0


@pytest.mark.parametrize("name", wf.WAVEFORMS)
def test_experimento_a_amplitudes_teoricas(name):
    N, A = 4800, 0.5
    bank = OscillatorBank(FS, 16, 440.0)
    amps, ph = wf.to_amp_phase(wf.absolute_coeffs(name, A, 16))
    bank.amp[:], bank.phase[:] = amps, ph
    x = render(bank, N)
    sp = an.analyze(x, FS, "rectangular")
    medidas = sp.amp[44*np.arange(1, 17)]
    assert np.allclose(medidas, amps, atol=1e-9)
    assert abs(an.estimate_f0(an.analyze(x[:4096], FS, "hann")) - 440) < 1.0


def test_reconstruccion_completa_y_monotonia():
    rng = np.random.default_rng(1)
    t = np.arange(4096)
    x = np.sin(2*np.pi*50*t/4096) + 0.3*np.sin(2*np.pi*200*t/4096) + 0.05*rng.standard_normal(4096)
    X = np.fft.rfft(x)
    full = rec.reconstruct(X, np.ones(len(X), bool), len(x))
    assert rec.mse(x, full) < 1e-25
    sers = []
    for frac in (0.01, 0.1, 0.5, 1.0):
        xh = rec.reconstruct(X, rec.top_fraction_mask(X, frac), len(x))
        sers.append(rec.ser_db(x, xh))
    assert sers == sorted(sers)


def test_reconstruccion_bilateral_igual_a_rfft():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(256)
    X = np.fft.rfft(x)
    a = rec.reconstruct(X, rec.top_fraction_mask(X, 0.1), 256)
    b = rec.reconstruct_twosided(x, 0.1)
    assert np.allclose(a, b, atol=1e-10)


def test_ser_infinita_si_error_cero():
    x = np.ones(10)
    assert rec.ser_db(x, x) == float("inf")


def test_ring_buffer_circular():
    r = RingBuffer(10)
    r.write(np.arange(7))
    r.write(np.arange(7, 14))
    assert np.allclose(r.latest(10), np.arange(4, 14))
    assert np.allclose(r.latest(3), [11, 12, 13])
    r2 = RingBuffer(10)
    r2.write([1, 2, 3])
    assert np.allclose(r2.latest(5), [0, 0, 1, 2, 3])


def test_engine_virtual_genera_y_escribe_en_buffer():
    eng = SynthEngine(fs=FS, use_audio_device=False)
    eng.start()
    eng.play()
    time.sleep(0.4)
    x = eng.ring.latest(4096)
    eng.stop()
    assert eng.mode == "detenido"
    assert np.max(np.abs(x)) > 0.1
    assert eng.bank.peak_bound() <= 1.0
