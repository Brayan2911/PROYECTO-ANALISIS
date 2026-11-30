"""Experimento B: influencia de la fase.  x(t) = A sin(w0 t) + (A/2) sin(3 w0 t + phi)

Uso:  python -m experiments.exp_b
"""
import csv

from experiments._common import out, plt, np
from fsl import analysis as an
from fsl import reconstruction as rec
from fsl.oscillators import OscillatorBank, render

FS, F0, A, N = 48000, 440.0, 0.5, 4800     # f0 alineada con la DFT (bin 44 y bin 132)
PHIS = [0.0, np.pi / 4, np.pi / 2, np.pi]
LABELS = ["0", "π/4", "π/2", "π"]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def main():
    fig, ax = plt.subplots(3, 4, figsize=(14, 8.5), sharex="row")
    rows = []
    for c, (phi, lab) in enumerate(zip(PHIS, LABELS)):
        bank = OscillatorBank(FS, 3, F0)
        bank.amp[:] = [A, 0.0, A / 2]
        bank.phase[:] = [0.0, 0.0, phi]
        bank.reset()
        x = render(bank, N)                                    # referencia temporal común: n = 0
        sp = an.analyze(x, FS, "rectangular")
        m1, m3 = sp.amp[44], sp.amp[132]
        p1, p3 = sp.phase[44], sp.phase[132]
        p1_t, p3_t = wrap(-np.pi / 2), wrap(phi - np.pi / 2)  # fase de X[m] para A sin(wt+phi): phi - pi/2
        x_magonly = np.fft.irfft(np.abs(sp.X), n=N)            # reconstrucción ignorando la fase
        rows.append([lab, m1, m3, p1, p1_t, p3, p3_t, np.max(np.abs(x)), np.sqrt(np.mean(x**2)),
                     rec.ser_db(x, x_magonly)])
        t = np.arange(int(2 * FS / F0)) / FS * 1000
        ax[0, c].plot(t, x[:len(t)])
        ax[0, c].set_title(f"φ = {lab}"); ax[0, c].set_xlabel("t (ms)"); ax[0, c].set_ylim(-0.9, 0.9)
        sel = sp.freqs <= 3000
        ax[1, c].stem(sp.freqs[sel][::10], sp.amp[sel][::10], basefmt=" ")
        ax[1, c].set_xlabel("f (Hz)"); ax[1, c].set_ylim(0, 0.6)
        mask = sp.amp > 1e-6
        ax[2, c].stem(sp.freqs[mask], sp.phase[mask], basefmt=" ")
        ax[2, c].set_xlabel("f (Hz)"); ax[2, c].set_ylim(-3.6, 3.6)
    ax[0, 0].set_ylabel("Amplitud"); ax[1, 0].set_ylabel("|X| (amplitud)"); ax[2, 0].set_ylabel("fase de X[m] (rad)")
    fig.suptitle("Experimento B — x(t)=A sin(ω0t)+(A/2) sin(3ω0t+φ), f0=440 Hz, N=4800 (rect.)")
    fig.tight_layout()
    fig.savefig(out("expB_fase.png"))

    with open(out("expB_tabla.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["phi", "A1_med", "A3_med", "fase1_med", "fase1_teo", "fase3_med", "fase3_teo",
                    "pico", "RMS", "SER_dB_reconstruyendo_solo_con_magnitud"])
        w.writerows(rows)
    print("φ    |A1|    |A3|    fase1 (med/teo)   fase3 (med/teo)    pico    RMS    SER(sin fase) dB")
    for r in rows:
        print(f"{r[0]:4s} {r[1]:.4f}  {r[2]:.4f}  {r[3]:+.3f}/{r[4]:+.3f}   {r[5]:+.3f}/{r[6]:+.3f}   "
              f"{r[7]:.4f}  {r[8]:.4f}  {r[9]:7.2f}")


if __name__ == "__main__":
    main()
