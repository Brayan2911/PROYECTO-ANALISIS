"""Experimento C: análisis y reconstrucción de audio con la DFT/IDFT.

Uso:
    python -m experiments.exp_c mi_grabacion.wav     # con tu propio WAV (recomendado)
    python -m experiments.exp_c                      # sin argumentos: usa una voz sintética de demostración
"""
import sys

from experiments._common import load_wav, make_demo_voice, out, plt, np, save_wav
from fsl import analysis as an
from fsl import reconstruction as rec
from scipy.io import wavfile


def main(path=None):
    if path:
        x, fs = load_wav(path)
        origen = path
    else:
        fs = 22050
        x = make_demo_voice(fs)
        wavfile.write(out("expC_original_demo.wav"), fs, (x * 32767).astype(np.int16))
        origen = "VOZ SINTÉTICA DE DEMOSTRACIÓN (usa tu propio WAV para el reporte)"
    N = len(x)
    print(f"Fuente: {origen}\nfs = {fs} Hz | N = {N} muestras | duración = {N/fs:.2f} s")

    # 1) Validación: DFT por definición vs FFT (segmento de 2048 muestras)
    seg = x[:2048]
    err_dft = np.max(np.abs(an.dft_direct(seg) - np.fft.fft(seg)))
    err_r2 = np.max(np.abs(an.fft_radix2(seg) - np.fft.fft(seg)))
    print(f"Validación (N=2048): max|DFT_def - FFT| = {err_dft:.2e} ; max|radix2 - FFT| = {err_r2:.2e}")

    # 2) DFT completa, espectro de magnitud, reconstrucción con todos los coeficientes
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(N, 1 / fs)
    amp = an.amplitude_from_dft(X, N, N)
    x_full = rec.reconstruct(X, np.ones(len(X), bool), N)
    print(f"100 %: max|x - x̂| = {np.max(np.abs(x - x_full)):.2e} | MSE = {rec.mse(x, x_full):.2e} | "
          f"SER = {rec.ser_db(x, x_full):.1f} dB (finita por el redondeo de punto flotante)")

    # 3) Conservar 10 % y 1 % de las componentes de mayor magnitud
    recs = {"100 %": x_full}
    stats = []
    for frac, lab in ((0.10, "10 %"), (0.01, "1 %")):
        mask = rec.top_fraction_mask(X, frac)
        xh = rec.reconstruct(X, mask, N)
        recs[lab] = xh
        energia = np.sum(np.abs(X[mask]) ** 2) / np.sum(np.abs(X) ** 2)
        stats.append((lab, int(mask.sum()), rec.mse(x, xh), rec.ser_db(x, xh), energia))
        save_wav(f"expC_rec_{lab.split()[0]}pct.wav", xh, fs, peak=0.8)
    save_wav("expC_rec_100pct.wav", x_full, fs, peak=0.8)
    save_wav("expC_original.wav", x, fs, peak=0.8)

    print("\nfracción | coef. conservados (unilaterales) | MSE | SER (dB) | energía conservada")
    for lab, M, e, s, en in stats:
        print(f"{lab:>8s} | {M:8d} de {len(X)} | {e:.3e} | {s:7.2f} | {100*en:6.2f} %")

    # 4) Curva error vs número de coeficientes
    fracs = np.logspace(-3, np.log10(0.95), 50)     # el 100 % (error ≈ 0) se reporta aparte
    sers, mses = [], []
    for fr in fracs:
        xh = rec.reconstruct(X, rec.top_fraction_mask(X, fr), N)
        sers.append(min(rec.ser_db(x, xh), 300.0)); mses.append(rec.mse(x, xh))

    # --- figuras
    fig, ax = plt.subplots(3, 2, figsize=(13, 10))
    t0 = int(0.25 * fs); L = int(0.03 * fs)
    tt = (np.arange(L) + t0) / fs * 1000
    ax[0, 0].plot(tt, x[t0:t0 + L], label="original", lw=1.4)
    ax[0, 0].plot(tt, recs["10 %"][t0:t0 + L], label="10 %", lw=1)
    ax[0, 0].plot(tt, recs["1 %"][t0:t0 + L], label="1 %", lw=1)
    ax[0, 0].set_title("Dominio del tiempo (segmento de 30 ms)"); ax[0, 0].set_xlabel("t (ms)"); ax[0, 0].legend()
    sel = freqs <= min(5000, fs / 2)
    ax[0, 1].plot(freqs[sel], an.magnitude_db(amp[sel]), lw=0.7, label="original")
    for lab in ("10 %", "1 %"):
        Xh = np.fft.rfft(recs[lab])
        ax[0, 1].plot(freqs[sel], an.magnitude_db(an.amplitude_from_dft(Xh, N, N)[sel]), lw=0.6, label=lab)
    ax[0, 1].set_ylim(-140, 0); ax[0, 1].set_title("Espectro de magnitud (dB)"); ax[0, 1].set_xlabel("f (Hz)")
    ax[0, 1].legend()
    mags = np.sort(np.abs(X))[::-1]
    ax[1, 0].semilogy(np.arange(1, len(mags) + 1), mags / mags[0])
    ax[1, 0].set_xscale("log"); ax[1, 0].set_title("Magnitudes ordenadas (normalizadas)")
    ax[1, 0].set_xlabel("índice de componente (ordenado)")
    cum = np.cumsum(mags ** 2) / np.sum(mags ** 2)
    ax[1, 1].semilogx(np.arange(1, len(mags) + 1) / len(mags) * 100, cum * 100)
    ax[1, 1].set_title("Energía acumulada vs % de componentes"); ax[1, 1].set_xlabel("% de componentes conservadas")
    ax[1, 1].set_ylabel("% de energía")
    ax[2, 0].semilogx(fracs * 100, sers); ax[2, 0].set_title("SER vs % de componentes")
    ax[2, 0].set_xlabel("% de componentes"); ax[2, 0].set_ylabel("SER (dB)")
    ax[2, 1].loglog(fracs * 100, mses); ax[2, 1].set_title("MSE vs % de componentes")
    ax[2, 1].set_xlabel("% de componentes"); ax[2, 1].set_ylabel("MSE")
    fig.tight_layout(); fig.savefig(out("expC_reconstruccion.png"))

    with open(out("expC_tabla.md"), "w") as f:
        f.write(f"Fuente: {origen}  \nfs = {fs} Hz, N = {N}\n\n| Fracción | Coeficientes (unilat.) | MSE | SER (dB) | Energía conservada |\n|---|---|---|---|---|\n")
        f.write(f"| 100 % | {len(X)} | {rec.mse(x, x_full):.2e} | {rec.ser_db(x, x_full):.1f} | 100 % |\n")
        for lab, M, e, s, en in stats:
            f.write(f"| {lab} | {M} | {e:.3e} | {s:.2f} | {100*en:.2f} % |\n")
    print("Resultados en", out(""))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
