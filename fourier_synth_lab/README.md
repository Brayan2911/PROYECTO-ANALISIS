# Fourier Synth Lab

Sintetizador aditivo de audio y analizador espectral en tiempo real (Proyecto Final de Análisis de Señales).

## Instalación

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
En Linux, `sounddevice` necesita PortAudio: `sudo apt install libportaudio2`.

## Ejecución

```bash
python main.py                       # aplicación interactiva
python -m pytest -q                  # pruebas unitarias del núcleo DSP
python -m experiments.exp_a          # Experimento A: formas de onda a 440 Hz
python -m experiments.exp_b          # Experimento B: influencia de la fase
python -m experiments.exp_c mi_voz.wav   # Experimento C: análisis y reconstrucción (tu propio WAV)
python -m experiments.exp_d          # Extra: aliasing, fuga espectral, resolución
```
Los resultados (figuras PNG, tablas CSV/MD y WAV) se guardan en `results/`.
Sin argumentos, `exp_c` usa una voz sintética de demostración; **para el reporte usa una grabación propia**.

Si no hay dispositivo de audio, la app arranca en "modo virtual" (todo funciona menos el sonido).

## Arquitectura

```
fsl/
  waveforms.py       coeficientes de Fourier (seno, cuadrada, triangular, sierra) y escalas
  oscillators.py     Banco de osciladores + motor de síntesis (acumulador de fase, rampas, anti-aliasing)
  ring_buffer.py     Búfer de muestras circular (fuente única para audio, osciloscopio y analizador)
  engine.py          Motor de audio (sounddevice, callback por bloques de 512) + modo virtual
  analysis.py        DFT por definición, FFT radix-2 propia, ventanas, espectro normalizado, picos, f0, armónicos
  reconstruction.py  IDFT, selección de componentes (% mayores, banda), MSE y SER
  gui.py             Interfaz (PySide6 + PyQtGraph)
experiments/         Experimentos A, B, C, D (reproducibles)
tests/               Pruebas unitarias
```

Flujo: `OscillatorBank.generate(B)` → `SynthEngine._fill` → (a) dispositivo de audio y (b) `RingBuffer`.
La GUI lee **solo del `RingBuffer`** (misma señal que suena) a ~25 Hz; el hilo de audio no hace FFT ni dibuja.

### Modelo matemático implementado

- Acumulador de fase por oscilador: `θ_k[n+1] = (θ_k[n] + 2π f_k/fs) mod 2π`, `x_k[n] = A_k sin(θ_k[n] + φ_k)`, `y = G Σ x_k`.
  El estado persiste entre bloques (sin discontinuidades); amplitud, fase y ganancia se interpolan linealmente dentro de cada bloque.
- Armónicos `f_k = k·f0`; se silencian los que incumplen `k·f0 < fs/2` (se puede desactivar para observar aliasing).
- Coeficientes negativos → amplitud positiva con fase π. Los presets se escalan **una sola vez** a un pico fijo (0.5), no por bloque.
- Espectro unilateral normalizado: `Â[m] = 2|X_w[m]| / Σ w[n]` (sin el factor 2 en DC ni Nyquist); dB: `20 log10(max(Â, ε)/A_ref)`.
- Frecuencia/amplitud de picos por interpolación parabólica en escala log; f0 = candidato que explica más energía armónica.
- Reconstrucción: `irfft` conservando magnitud **y fase** de los coeficientes elegidos (simetría conjugada automática);
  `reconstruct_twosided` valida lo mismo con DFT/IDFT bilaterales por definición.

## Mapa requerimiento → módulo

| ID | Dónde |
|---|---|
| RF01–RF05 | `oscillators.py` (16 osciladores, f0, amplitud y fase por oscilador, mezcla) |
| RF06, RF12 | `engine.py` + botón Reproducir/Pausa y volumen en `gui.py` |
| RF07 | Osciloscopio (con disparo por cruce ascendente) en `gui.py` |
| RF08 | `analysis.analyze` + panel de espectro de magnitud y fase |
| RF09 | `waveforms.py` + selector de forma de onda |
| RF10 | `reconstruction.py` + pestaña "Reconstrucción (IDFT)" |
| RF11 | Selector de fs, tamaño de bloque N, ventana, escala; modo sin protección anti-aliasing |

## Guion de la demostración (sección 13.4)

1. Forma de onda *Sinusoidal*, **Reproducir** (volumen inicial 20 %).
2. Forma de onda *Cuadrada*, 8 osciladores activos: se ven solo armónicos impares 1/k.
3. Mover la amplitud de un oscilador (p. ej. el 3) → cambia el espectro y el timbre.
4. Mover su fase (−180°…180°) → cambia la forma temporal, no la magnitud.
5. Observar los cambios en el espectro (lineal/dB, ventana rectangular vs Hann).
6. Audio continuo sin clics al mover controles.
7. Pestaña *Reconstrucción*: **Capturar**, bajar el % de componentes y ver MSE/SER.
8. Explicar: fuga espectral (rect. vs Hann), resolución Δf = fs/N, aliasing (bajar fs a 8000 y desactivar protección).

## Notas

- La GUI usa la API estándar de PySide6/PyQtGraph. El núcleo DSP, los experimentos y el motor están cubiertos por pruebas;
  verifica la interfaz en tu equipo y ajusta lo que haga falta según tu versión de PySide6.
- Con `fs = 8000` los armónicos > 4000 Hz se marcan "(> Nyquist)" y se silencian mientras la protección esté activa.
