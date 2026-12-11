"""
klatschen.py – Was ein Mikrofonring "hört", wenn jemand in die Hände klatscht.

Das ist der Kern von doa_sim.py in wenigen Zeilen:
Geometrie → Laufzeiten → Signale. Noch ohne Rauschen und ohne Algorithmus.

Ausprobieren: QUELLE_DEG oder R ändern. Überleg dir VOR dem Ausführen,
welches Mikrofon zuerst etwas hört und wie groß der Zeitunterschied wird.
"""
import numpy as np
import matplotlib.pyplot as plt

C = 343.0          # Schallgeschwindigkeit in m/s
FS = 48_000        # Abtastrate: 48 000 Messwerte pro Sekunde → alle 20,8 µs einer
R = 0.06           # Ringradius in m
N_MICS = 8
QUELLE_DEG = 0   # aus dieser Richtung kommt der Klatscher

# 1) Wo sitzen die Mikrofone?
winkel = np.radians(np.arange(N_MICS) * 360 / N_MICS)    # 0°, 45°, 90°, ...
x = R * np.cos(winkel)
y = R * np.sin(winkel)

# 2) Wie viel früher oder später kommt der Schall an jedem Mikrofon an?
#    Ein Mikrofon, das Richtung Quelle "vorgeschoben" ist, wird früher getroffen.
#    Wie weit es vorgeschoben ist = seine Position, projiziert auf die Quellrichtung.
richtung = np.radians(QUELLE_DEG)
vorsprung_m = x * np.cos(richtung) + y * np.sin(richtung)   # in Metern
verzoegerung_s = -vorsprung_m / C                           # in Sekunden (negativ = früher)

print("Ankunft relativ zur Ringmitte:")
for i in range(N_MICS):
    print(f"  M{i}: {verzoegerung_s[i] * 1e6:+7.1f} µs  = {verzoegerung_s[i] * FS:+5.1f} Samples")

# 3) Was nimmt jedes Mikrofon auf? Derselbe kurze Knall, nur zeitlich verschoben.
def knall(t):
    return np.exp(-(t / 60e-6) ** 2)          # ein ca. 0,1 ms kurzer Impuls

t_fein = np.linspace(-0.4e-3, 0.4e-3, 2000)   # "echte" Zeit, sehr fein
t_samples = np.arange(-19, 20) / FS            # nur die Zeitpunkte, an denen gemessen wird

# 4) Zeichnen
fig, (ax_ring, ax_sig) = plt.subplots(1, 2, figsize=(11, 4.8), width_ratios=[1, 1.5])

ax_ring.add_patch(plt.Circle((0, 0), R * 100, fill=False, color="#c3c2b7"))
ax_ring.scatter(x * 100, y * 100, s=60, color="#2a78d6", zorder=3)
for i in range(N_MICS):
    ax_ring.annotate(f"M{i}", (x[i] * 100 * 1.3, y[i] * 100 * 1.3), ha="center", va="center")
pfeil = R * 100 * 1.9
ax_ring.annotate("", xy=(pfeil * np.cos(richtung), pfeil * np.sin(richtung)), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", ls="--", color="#52514e"))
ax_ring.text(pfeil * 1.2 * np.cos(richtung), pfeil * 1.2 * np.sin(richtung),
             f"Quelle\n{QUELLE_DEG}°", ha="center", va="center", color="#52514e")
ax_ring.set_xlim(-R * 260, R * 260)
ax_ring.set_ylim(-R * 260, R * 260)
ax_ring.set_aspect("equal")
ax_ring.set_xlabel("x [cm]")
ax_ring.set_ylabel("y [cm]")
ax_ring.set_title("Ring von oben")

for i in range(N_MICS):
    d = verzoegerung_s[i]
    ax_sig.plot(t_fein * 1e3, knall(t_fein - d) * 0.8 + i, color="#2a78d6", lw=1.5)
    ax_sig.plot(t_samples * 1e3, knall(t_samples - d) * 0.8 + i, "o", ms=3.5, color="#2a78d6")
ax_sig.axvline(0, color="#898781", ls=":", lw=1)
ax_sig.text(0.01, N_MICS - 0.15, "Ringmitte", color="#898781", fontsize=9)
ax_sig.set_yticks(range(N_MICS), [f"M{i}" for i in range(N_MICS)])
ax_sig.set_xlabel("Zeit [ms]   (Punkte = die Werte, die der Mikrocontroller wirklich bekommt)")
ax_sig.set_title("Derselbe Knall an jedem Mikrofon")
for ax in (ax_ring, ax_sig):
    ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig("klatschen.png", dpi=150)
plt.show()
