"""Experimento D (objetivo 8): aliasing, fuga espectral y resolución frecuencial.

Uso:  python -m experiments.exp_d
"""
from experiments._common import out, plt, np
from fsl import analysis as an
from fsl.oscillators import OscillatorBank, render


def tone(fs, f, n, A=0.5, protection=False):
    b = OscillatorBank(fs, 1, f)
    b.amp[:] = [A]
    b.set_alias_protection(protection)
    b.reset()
    return render(b, n)


def aliasing():
    fs, N = 8000, 4096
    ftrue = np.arange(100, 7901, 100.0)
    fmeas, fteo = [], []
    for f in ftrue:
        sp = an.analyze(tone(fs, f, N), fs, "hann")
        i = int(np.argmax(sp.amp))
        fmeas.append(an._parabolic(sp.amp, i)[0] * sp.df if 0 < i < len(sp.amp) - 1 else i * sp.df)
        fteo.append(abs(f - fs * round(f / fs)))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ftrue, ftrue, "k--", lw=0.8, label="f real")
    ax[0].plot(ftrue, fteo, "r-", lw=3, alpha=0.3, label="frecuencia aparente teórica |f - fs·round(f/fs)|")
    ax[0].plot(ftrue, fmeas, "b.", label="medida con FFT")
    ax[0].axvline(fs / 2, color="g", ls=":", label="Nyquist (fs/2)")
    ax[0].set_xlabel("f real (Hz)"); ax[0].set_ylabel("f medida (Hz)"); ax[0].legend(fontsize=7)
    ax[0].set_title("Aliasing: fs = 8000 Hz, protección desactivada")
    for f, c in ((3000, "C0"), (5000, "C3")):
        sp = an.analyze(tone(fs, f, N), fs, "hann")
        ax[1].plot(sp.freqs, an.magnitude_db(sp.amp), c, lw=0.9, label=f"f = {f} Hz")
    ax[1].set_ylim(-120, 0); ax[1].set_xlabel("f (Hz)"); ax[1].set_ylabel("dB"); ax[1].legend()
    ax[1].set_title("Un tono de 5000 Hz aparece en 3000 Hz")
    fig.tight_layout(); fig.savefig(out("expD_aliasing.png"))
    print("Aliasing: error máx. |f_med - f_aparente| =", f"{np.max(np.abs(np.array(fmeas)-np.array(fteo))):.2f} Hz")


def fuga():
    fs, N = 48000, 4096
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharey=True)
    for r, (lab, m) in enumerate((("alineado (bin 100)", 100.0), ("no alineado (bin 100.5)", 100.5))):
        f = m * fs / N
        x = tone(fs, f, N)
        for c, win in enumerate(("rectangular", "hann")):
            sp = an.analyze(x, fs, win)
            sel = sp.freqs <= 3 * f
            ax[r, c].plot(sp.freqs[sel], an.magnitude_db(sp.amp[sel]), lw=0.8)
            ax[r, c].set_ylim(-140, 0)
            ax[r, c].set_title(f"{lab} — {win}\nA_est(máx bin) = {sp.amp.max():.4f} (A real = 0.5)")
            ax[r, c].set_xlabel("f (Hz)"); ax[r, c].set_ylabel("dB")
            print(f"Fuga | {lab:24s} {win:11s}: máx |X| estimada = {sp.amp.max():.4f}")
    fig.tight_layout(); fig.savefig(out("expD_fuga.png"))


def resolucion():
    fs, f1, df_tones = 48000, 1000.0, 40.0
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharey=True)
    for r, N in enumerate((1024, 4096)):
        x = tone(fs, f1, N) + tone(fs, f1 + df_tones, N)
        for c, win in enumerate(("rectangular", "hann")):
            sp = an.analyze(x, fs, win)
            sel = (sp.freqs > 800) & (sp.freqs < 1250)
            ax[r, c].plot(sp.freqs[sel], an.magnitude_db(sp.amp[sel]), ".-", lw=0.8)
            ax[r, c].axvline(f1, color="r", ls=":", lw=0.8); ax[r, c].axvline(f1 + df_tones, color="r", ls=":", lw=0.8)
            ax[r, c].set_ylim(-100, 5)
            ax[r, c].set_title(f"N = {N} (Δf = {fs/N:.1f} Hz, T = {N/fs*1000:.1f} ms) — {win}")
            ax[r, c].set_xlabel("f (Hz)"); ax[r, c].set_ylabel("dB")
    fig.suptitle(f"Dos tonos separados {df_tones:.0f} Hz (líneas rojas)")
    fig.tight_layout(); fig.savefig(out("expD_resolucion.png"))


def main():
    aliasing(); fuga(); resolucion()
    print("Resultados en", out(""))


if __name__ == "__main__":
    main()
