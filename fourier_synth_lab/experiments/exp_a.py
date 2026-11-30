"""Experimento A: síntesis de señales periódicas (f0 = 440 Hz).

Uso (desde la raíz del proyecto):  python -m experiments.exp_a
"""
import csv

from experiments._common import *   # noqa: F401,F403
from experiments._common import out, save_wav, plt, np
from fsl import analysis as an
from fsl import waveforms as wf
from fsl.oscillators import OscillatorBank, render

FS, F0, A, K = 48000, 440.0, 0.5, 16
N_ALIGN = 4800      # 440 Hz * 4800 / 48000 = bin 44 exacto -> sin fuga con ventana rectangular
N_STD = 4096        # tamaño sugerido (440 Hz NO cae en un bin)


def synth(name, k_terms=K, n=N_ALIGN, A=A, f0=F0):
    bank = OscillatorBank(FS, max(k_terms, 1), f0)
    amps, ph = wf.to_amp_phase(wf.absolute_coeffs(name, A, k_terms))
    bank.amp[:], bank.phase[:] = amps, ph
    return render(bank, n), amps


def main():
    rows = []
    fig, ax = plt.subplots(4, 3, figsize=(13, 10))
    for r, name in enumerate(wf.WAVEFORMS):
        x, amps = synth(name)
        sp_a = an.analyze(x, FS, "rectangular")                 # alineado: sin fuga
        sp_h = an.analyze(x[:N_STD], FS, "hann")                # tamaño sugerido + Hann
        f0_est = an.estimate_f0(sp_h)
        meas_h = {k: (fm, a) for k, _, fm, a in an.measure_harmonics(sp_h, F0, 8)}
        for k in range(1, 9):
            teo = amps[k - 1]
            med = sp_a.amp[44 * k]
            rows.append([name, k, k * F0, teo, med, abs(med - teo), meas_h[k][0], meas_h[k][1]])
        # --- tiempo
        t = np.arange(int(3 * FS / F0)) / FS * 1000
        ax[r, 0].plot(t, x[:len(t)])
        ax[r, 0].set_title(f"{wf.LABELS[name]} — dominio del tiempo")
        ax[r, 0].set_xlabel("t (ms)"); ax[r, 0].set_ylabel("Amplitud")
        # --- espectro lineal (alineado, rectangular) + teoría
        sel = sp_a.freqs <= 8000
        ax[r, 1].plot(sp_a.freqs[sel], sp_a.amp[sel], lw=0.8, label="FFT (N=4800, rect.)")
        ax[r, 1].plot(F0 * np.arange(1, K + 1), amps, "r.", ms=7, label="teórico")
        ax[r, 1].set_title("Espectro de magnitud (lineal)")
        ax[r, 1].set_xlabel("f (Hz)"); ax[r, 1].set_ylabel("Amplitud"); ax[r, 1].legend()
        # --- espectro dB con Hann N=4096
        selh = sp_h.freqs <= 8000
        ax[r, 2].plot(sp_h.freqs[selh], an.magnitude_db(sp_h.amp[selh]), lw=0.8)
        ax[r, 2].set_ylim(-120, 0)
        ax[r, 2].set_title(f"Espectro (dB, N=4096, Hann) — f0 est. = {f0_est:.1f} Hz")
        ax[r, 2].set_xlabel("f (Hz)"); ax[r, 2].set_ylabel("dB (ref. 1)")
        save_wav(f"audio_A_{name}.wav", synth(name, n=FS)[0], FS)      # 1 s de audio para escucharla
        print(f"{wf.LABELS[name]:18s} f0 estimada = {f0_est:8.2f} Hz | "
              f"máx |A_teo - A_exp| = {max(abs(row[3]-row[4]) for row in rows if row[0]==name):.2e}")
    fig.tight_layout()
    fig.savefig(out("expA_formas_de_onda.png"))

    # --- tabla CSV y Markdown
    with open(out("expA_tabla.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["forma", "k", "f_teorica_Hz", "A_teorica", "A_exp_rect_alineada", "error_abs",
                    "f_medida_hann_Hz", "A_medida_hann_N4096"])
        w.writerows(rows)
    with open(out("expA_tabla.md"), "w") as f:
        f.write(f"Amplitud absoluta (A = {A}). Teórica = A·escala·coef. relativo; "
                "Exp = FFT N=4800 rectangular (alineada); Hann = N=4096 con ventana Hann.\n\n")
        for name in wf.WAVEFORMS:
            f.write(f"### {wf.LABELS[name]}\n\n| k | f (Hz) | A teórica | A exp. (rect) | A medida (Hann 4096) |\n|---|---|---|---|---|\n")
            for row in rows:
                if row[0] == name:
                    f.write(f"| {row[1]} | {row[2]:.0f} | {row[3]:.5f} | {row[4]:.5f} | {row[7]:.5f} |\n")
            f.write("\n")

    # --- fenómeno de Gibbs: cuadrada con distinto número de términos
    fig2, a2 = plt.subplots(1, 1, figsize=(8, 3.5))
    for kt in (3, 8, 16, 64):
        x, _ = synth("cuadrada", k_terms=kt, n=int(2 * FS / F0))
        a2.plot(np.arange(len(x)) / FS * 1000, x, label=f"{kt} términos (armónicos hasta k={kt})")
    a2.set_xlabel("t (ms)"); a2.set_ylabel("Amplitud"); a2.legend(fontsize=7)
    a2.set_title("Cuadrada: aproximación de la serie con un número finito de términos (Gibbs)")
    fig2.tight_layout()
    fig2.savefig(out("expA_gibbs.png"))
    print("Resultados en", out(""))


if __name__ == "__main__":
    main()
