#!/usr/bin/env python3
"""
doa_sim.py – Richtungsschätzung (DOA) mit einem 8-Mikrofon-Ring, simuliert
==========================================================================

Was das Skript macht
--------------------
1. Es erzeugt ein künstliches Drohnengeräusch: 4 Rotoren, jeder mit einem
   Grundton (Blattfolgefrequenz) und vielen Obertönen, dazu etwas
   breitbandiges Strömungsrauschen.
2. Es berechnet für jedes Mikrofon im Ring, wie viel früher oder später die
   Schallwelle dort ankommt als in der Ringmitte, und verzögert das Signal
   entsprechend. Dazu kommt unabhängiges Rauschen pro Mikrofon.
3. SRP-PHAT probiert 360 Richtungen durch: Für jede Richtung werden die
   8 Signale so verschoben, als käme der Schall genau von dort, und
   aufsummiert. Passt die Richtung, addieren sie sich auf, sonst löschen sie
   sich teilweise aus. Das Maximum ist die geschätzte Richtung.
4. Das Ganze wird für mehrere Ringradien und Rauschpegel wiederholt.

Setup (Fedora, einmalig)
------------------------
    python3 -m venv ~/venvs/thesis
    source ~/venvs/thesis/bin/activate
    pip install numpy matplotlib
    # falls keine Plot-Fenster aufgehen:  sudo dnf install python3-tkinter

Aufruf
------
    python doa_sim.py              # Beispiel + Radiusvergleich (ca. 1 min)
    python doa_sim.py --quick      # weniger Durchläufe (ca. 15 s)
    python doa_sim.py --help       # alle Optionen

Die Plots landen zusätzlich als PNG im Ordner ./plots neben dem Skript.

Was diese Simulation NICHT abbildet (bewusst, für den Anfang)
-------------------------------------------------------------
Reflexionen (Boden, Wände), Wind, Mikrofon-Toleranzen, Abtast-Jitter,
mehrere Schallquellen, bewegte Drohne. Die Ergebnisse sind deshalb
optimistisch. Genau diese Punkte kannst du Schritt für Schritt einbauen.
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Parameter – hier darfst (und sollst) du herumspielen
# ---------------------------------------------------------------------------
C_SOUND = 343.0                      # Schallgeschwindigkeit in m/s (ca. 20 °C)
FS = 48_000                          # Abtastrate in Hz
N_MICS = 8                           # Anzahl Mikrofone im Ring
RADII_M = [0.04, 0.06, 0.10]         # Ringradien, die verglichen werden (in m)
SNRS_DB = [10, 0, -5, -10, -15, -20]  # Signal-Rausch-Abstand pro Mikrofon (dB)
DURATION_S = 0.5                     # Länge eines Messfensters → eine Richtung pro 0,5 s
FRAME = 2048                         # FFT-Länge in Samples (2048 / 48 kHz ≈ 43 ms)
HOP = 1024                           # Vorschub zwischen Frames (50 % Überlappung)
F_MIN, F_MAX = 200.0, 6000.0         # Frequenzband, das SRP-PHAT auswertet (Hz)
ELEVATION_DEG = 20.0                 # Höhenwinkel der Drohne über dem Horizont
ANGLE_STEP_DEG = 1.0                 # Auflösung des Suchrasters
OUTLIER_DEG = 10.0                   # ab diesem Fehler zählt eine Schätzung als "daneben"

PAD = 256                            # Rand, der nach dem Verzögern weggeschnitten wird

# Farben/Stil für die Plots (farbenblind-geprüft, siehe Ende der Datei)
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]


# ---------------------------------------------------------------------------
# 1) Geometrie
# ---------------------------------------------------------------------------
def mic_positions(radius_m, n_mics=N_MICS):
    """x/y-Position jedes Mikrofons (in m). Mikrofon 0 liegt bei 0°, dann
    gegen den Uhrzeigersinn gleichmäßig verteilt."""
    phi = 2 * np.pi * np.arange(n_mics) / n_mics
    return radius_m * np.column_stack([np.cos(phi), np.sin(phi)])


def arrival_delays(mic_pos, azimuth_deg, elevation_deg=0.0):
    """Ankunftszeit an jedem Mikrofon relativ zur Ringmitte, in Sekunden.

    Annahme Fernfeld: Die Drohne ist so weit weg, dass die Welle am Ring
    eben ist. Ein Mikrofon, das näher zur Quelle liegt, hört den Schall
    früher → negative Verzögerung.

    azimuth_deg darf eine Zahl oder ein Array sein. Rückgabe: (Richtungen, Mikrofone).
    """
    az = np.radians(np.atleast_1d(azimuth_deg))
    el = np.radians(elevation_deg)
    # Einheitsvektor Richtung Quelle, projiziert auf die Ringebene.
    # Bei Elevation > 0 wird er kürzer: der flache Ring "sieht" weniger Laufzeitunterschied.
    direction = np.cos(el) * np.stack([np.cos(az), np.sin(az)], axis=-1)
    return -(direction @ mic_pos.T) / C_SOUND


# ---------------------------------------------------------------------------
# 2) Signale
# ---------------------------------------------------------------------------
def drone_signal(n_samples, fs, rng):
    """Grobes Modell eines Quadrocopters, auf Effektivwert 1 normiert."""
    t = np.arange(n_samples) / fs
    tonal = np.zeros(n_samples)
    for _ in range(4):                                   # 4 Rotoren
        f0 = rng.uniform(170.0, 230.0)                   # Blattfolgefrequenz in Hz
        for k in range(1, int(8000 // f0) + 1):          # Obertöne bis 8 kHz
            phase = rng.uniform(0, 2 * np.pi)
            tonal += (1.0 / k) * np.sin(2 * np.pi * k * f0 * t + phase)
    tonal /= np.std(tonal)

    # Breitbandiges Strömungsrauschen, Leistung fällt mit 1/f ("rosa")
    spec = np.fft.rfft(rng.standard_normal(n_samples))
    f = np.fft.rfftfreq(n_samples, 1 / fs)
    spec[0] = 0.0
    spec[1:] /= np.sqrt(f[1:])
    broadband = np.fft.irfft(spec, n_samples)
    broadband /= np.std(broadband)

    s = tonal + 0.3 * broadband
    return s / np.std(s)


def record(source, fs, delays_s):
    """Was die Mikrofone 'hören': das Quellsignal, pro Mikrofon verzögert.

    Die Verzögerung passiert im Frequenzbereich (Phasendrehung), damit auch
    Bruchteile eines Samples exakt gehen – die Laufzeitunterschiede am Ring
    sind nur wenige Samples groß. Rückgabe: (Mikrofone, Samples).
    """
    n = len(source)
    spectrum = np.fft.rfft(source)
    f = np.fft.rfftfreq(n, 1 / fs)
    shifted = spectrum[None, :] * np.exp(-2j * np.pi * f[None, :] * delays_s[:, None])
    x = np.fft.irfft(shifted, n, axis=1)
    return x[:, PAD:-PAD]           # Ränder weg (die FFT-Verschiebung ist zyklisch)


def add_noise(x, snr_db, rng):
    """Unabhängiges weißes Rauschen pro Mikrofon mit gegebenem SNR."""
    p_signal = np.mean(x ** 2)
    p_noise = p_signal / 10 ** (snr_db / 10)
    return x + rng.standard_normal(x.shape) * np.sqrt(p_noise)


# ---------------------------------------------------------------------------
# 3) SRP-PHAT
# ---------------------------------------------------------------------------
class SrpPhat:
    """Steered Response Power mit PHAT-Gewichtung.

    Alles, was nur von der Geometrie abhängt (die 'Steering'-Phasen für jede
    Richtung und Frequenz), wird einmal im Konstruktor vorberechnet. Auf dem
    STM32 wäre das genauso: eine Tabelle im Flash/RAM.
    """

    def __init__(self, mic_pos, fs=FS, frame=FRAME, hop=HOP,
                 f_min=F_MIN, f_max=F_MAX, step_deg=ANGLE_STEP_DEG):
        self.frame, self.hop = frame, hop
        self.window = np.hanning(frame).astype(np.float32)
        self.grid_deg = np.arange(0.0, 360.0, step_deg)

        freqs = np.fft.rfftfreq(frame, 1 / fs)
        self.band = (freqs >= f_min) & (freqs <= f_max)
        f = freqs[self.band]

        # Erwartete Verzögerung für jede Suchrichtung (Elevation unbekannt → 0 angenommen)
        tau = arrival_delays(mic_pos, self.grid_deg)                       # (A, M)
        # Phasendrehung, die genau diese Verzögerung wieder rückgängig macht
        self.steer = np.exp(2j * np.pi * f[:, None, None] * tau[None, :, :]).astype(np.complex64)  # (F, A, M)

    def __call__(self, x):
        """x: (Mikrofone, Samples) → normierte Leistung pro Suchrichtung (0..1)."""
        n_mics, n = x.shape
        starts = range(0, n - self.frame + 1, self.hop)
        frames = np.stack([x[:, s:s + self.frame] for s in starts], axis=-1)    # (M, N, T)
        X = np.fft.rfft(frames * self.window[None, :, None], axis=1)[:, self.band, :]

        # PHAT: nur die Phase behalten, Betrag auf 1 setzen. Dadurch zählt jede
        # Frequenz gleich viel, egal wie laut sie ist → schärfere Peaks.
        X = X / (np.abs(X) + 1e-12)
        X = X.transpose(1, 0, 2).astype(np.complex64)                            # (F, M, T)

        # Für jede Frequenz: (A×M)-Matrix mal (M×T) → Summe der ausgerichteten Signale
        Y = self.steer @ X                                                       # (F, A, T)
        power = np.sum(np.abs(Y) ** 2, axis=(0, 2))

        # Jedes Mikrofon steuert mit sich selbst einen konstanten Anteil bei
        # (|X_m|² = 1). Der verrät nichts über die Richtung → abziehen.
        # Was übrig bleibt, ist die Summe der GCC-PHAT-Werte aller 28 Mikrofonpaare.
        power -= n_mics * X.shape[0] * X.shape[2]
        return (power - power.min()) / (power.max() - power.min())

    def estimate(self, x):
        power = self(x)
        return self.grid_deg[np.argmax(power)], power


def angle_error(a_deg, b_deg):
    """Kleinster Winkelabstand (359° und 1° liegen 2° auseinander, nicht 358°)."""
    return np.abs((a_deg - b_deg + 180.0) % 360.0 - 180.0)


# ---------------------------------------------------------------------------
# 4) Experimente
# ---------------------------------------------------------------------------
def run_example(radius_m, azimuth_deg, snr_db, rng):
    mic_pos = mic_positions(radius_m)
    n = int(DURATION_S * FS) + 2 * PAD
    src = drone_signal(n, FS, rng)
    x = add_noise(record(src, FS, arrival_delays(mic_pos, azimuth_deg, ELEVATION_DEG)[0]), snr_db, rng)
    est, power = SrpPhat(mic_pos).estimate(x)
    print(f"\nBeispiel: Radius {radius_m * 100:.0f} cm, SNR {snr_db} dB, Elevation {ELEVATION_DEG:.0f}°")
    print(f"  wahre Richtung   {azimuth_deg:6.1f}°")
    print(f"  geschätzt        {est:6.1f}°   (Fehler {angle_error(est, azimuth_deg):.1f}°)")
    return mic_pos, est, power


def compare_radii(radii, snrs, n_trials, rng):
    """Mittlerer Fehler und Ausreißerquote für jede Kombination Radius × SNR.

    Pro Durchlauf: zufällige Richtung, zufälliges Drohnensignal. Alle Radien
    bekommen dasselbe Signal und dasselbe Rauschen → fairer Vergleich.
    """
    estimators = {r: SrpPhat(mic_positions(r)) for r in radii}
    errors = np.zeros((len(radii), len(snrs), n_trials))
    n = int(DURATION_S * FS) + 2 * PAD

    for t in range(n_trials):
        print(f"\r  Durchlauf {t + 1}/{n_trials}", end="", flush=True)
        az_true = rng.uniform(0.0, 360.0)
        src = drone_signal(n, FS, rng)
        noise_seed = int(rng.integers(2 ** 31))
        for i, r in enumerate(radii):
            clean = record(src, FS, arrival_delays(mic_positions(r), az_true, ELEVATION_DEG)[0])
            noise_rng = np.random.default_rng(noise_seed)
            for j, snr in enumerate(snrs):
                est, _ = estimators[r].estimate(add_noise(clean, snr, noise_rng))
                errors[i, j, t] = angle_error(est, az_true)
    print()
    return errors


def print_table(radii, snrs, errors):
    mae = errors.mean(axis=2)
    outliers = (errors > OUTLIER_DEG).mean(axis=2) * 100
    head = "".join(f"{s:>+10d} dB" for s in snrs)
    print(f"\nMittlerer Winkelfehler [°]  (in Klammern: % Schätzungen > {OUTLIER_DEG:.0f}° daneben)")
    print(f"{'Radius':<8}{head}")
    for i, r in enumerate(radii):
        cells = "".join(f"{mae[i, j]:>7.1f} ({outliers[i, j]:>3.0f})" for j in range(len(snrs)))
        print(f"{r * 100:>4.0f} cm {cells}")


# ---------------------------------------------------------------------------
# 5) Plots
# ---------------------------------------------------------------------------
def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 1.8,
        "font.size": 10, "legend.frameon": False,
    })


def plot_example(mic_pos, az_true, az_est, power, grid_deg, radius_m, snr_db):
    fig = plt.figure(figsize=(10, 4.6))

    # Links: Geometrie des Rings
    ax = fig.add_subplot(1, 2, 1)
    p = mic_pos * 100
    ax.add_patch(plt.Circle((0, 0), radius_m * 100, fill=False, color=AXIS, lw=1))
    ax.scatter(p[:, 0], p[:, 1], s=60, color=SERIES[0], zorder=3, edgecolor=SURFACE, linewidth=1.5)
    for k, (px, py) in enumerate(p):
        ax.annotate(f"M{k}", (px, py), xytext=(px * 1.28, py * 1.28), ha="center", va="center",
                    color=INK_2, fontsize=9)
    L = radius_m * 100 * 1.9
    a = np.radians(az_true)
    ax.annotate("", xy=(L * np.cos(a), L * np.sin(a)), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1.4, linestyle="--"))
    ax.text(L * np.cos(a) * 1.2, L * np.sin(a) * 1.2, f"Drohne\n{az_true:.0f}°",
            ha="center", va="center", color=INK_2, fontsize=9)
    lim = L * 1.35
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("x [cm]")
    ax.set_ylabel("y [cm]")
    ax.grid(True)
    ax.set_title(f"Ring mit {len(mic_pos)} Mikrofonen, r = {radius_m * 100:.0f} cm", pad=18)

    # Rechts: SRP-PHAT-Leistung über alle Richtungen
    ax = fig.add_subplot(1, 2, 2, projection="polar")
    th = np.radians(np.append(grid_deg, grid_deg[0]))
    ax.plot(th, np.append(power, power[0]), color=SERIES[0])
    ax.plot([np.radians(az_true)] * 2, [0, 1.05], color=INK_2, lw=1.2, ls="--")
    ax.scatter([np.radians(az_est)], [power.max()], s=50, color=SERIES[0], zorder=3,
               edgecolor=SURFACE, linewidth=1.5)
    ax.annotate(f"Schätzung {az_est:.0f}°", (np.radians(az_est), 1.0), xytext=(10, 10),
                textcoords="offset points", color=INK, fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_yticklabels([])
    ax.tick_params(colors=MUTED)
    ax.grid(color=GRID)
    ax.spines["polar"].set_color(AXIS)
    ax.set_title(f"SRP-PHAT-Leistung je Richtung (SNR {snr_db:g} dB)", pad=18)

    fig.tight_layout()
    return fig


def plot_comparison(radii, snrs, errors):
    mae = errors.mean(axis=2)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    j_low = int(np.argmin(snrs))                      # niedrigstes SNR = größter Fehler
    for i, r in enumerate(radii):
        ax.plot(snrs, mae[i], color=SERIES[i % len(SERIES)], marker="o", ms=6,
                markeredgecolor=SURFACE, markeredgewidth=1.2, label=f"r = {r * 100:.0f} cm")
        # Direkte Beschriftung links neben dem schlechtesten Punkt
        ax.annotate(f"{r * 100:.0f} cm", (snrs[j_low], mae[i, j_low]), xytext=(-9, 0),
                    textcoords="offset points", ha="right", va="center", color=INK_2, fontsize=9)
    ax.set_yscale("log")
    ticks = [t for t in (0.1, 0.3, 1, 3, 10, 30, 100) if mae.min() * 0.7 <= t <= mae.max() * 1.5]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}°" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(min(snrs) - 4.5, max(snrs) + 1.5)
    ax.set_xlabel("SNR pro Mikrofon [dB]")
    ax.set_ylabel("mittlerer Winkelfehler (log)")
    ax.set_xticks(snrs)
    ax.grid(True, which="major", axis="y")
    ax.legend(loc="upper right")
    ax.set_title(f"Radiusvergleich ({errors.shape[2]} Durchläufe je Punkt, Elevation {ELEVATION_DEG:.0f}°)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="DOA-Simulation für einen Mikrofonring")
    ap.add_argument("--trials", type=int, default=40, help="Durchläufe je Radius/SNR (Standard 40)")
    ap.add_argument("--quick", action="store_true", help="nur 10 Durchläufe")
    ap.add_argument("--radius", type=float, default=0.06, help="Radius für das Beispiel in m")
    ap.add_argument("--azimuth", type=float, default=130.0, help="Drohnenrichtung im Beispiel in °")
    ap.add_argument("--snr", type=float, default=0.0, help="SNR im Beispiel in dB")
    ap.add_argument("--seed", type=int, default=1, help="Zufalls-Seed (gleicher Seed → gleiche Ergebnisse)")
    ap.add_argument("--no-show", action="store_true", help="Plots nur speichern, nicht anzeigen")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(__file__).resolve().parent / "plots"
    out.mkdir(exist_ok=True)
    style()

    mic_pos, est, power = run_example(args.radius, args.azimuth, args.snr, rng)
    grid = np.arange(0.0, 360.0, ANGLE_STEP_DEG)
    fig1 = plot_example(mic_pos, args.azimuth, est, power, grid, args.radius, args.snr)
    fig1.savefig(out / "beispiel.png", dpi=150)

    n_trials = 10 if args.quick else args.trials
    print(f"\nRadiusvergleich: {len(RADII_M)} Radien × {len(SNRS_DB)} SNR-Stufen × {n_trials} Durchläufe")
    errors = compare_radii(RADII_M, SNRS_DB, n_trials, rng)
    print_table(RADII_M, SNRS_DB, errors)
    fig2 = plot_comparison(RADII_M, SNRS_DB, errors)
    fig2.savefig(out / "radiusvergleich.png", dpi=150)

    print(f"\nPlots gespeichert in {out}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()

# Farben: die drei Linienfarben wurden auf Unterscheidbarkeit bei
# Farbsehschwäche geprüft; zusätzlich sind die Linien direkt beschriftet.
