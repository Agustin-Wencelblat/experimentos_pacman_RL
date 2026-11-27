import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pacman"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Wedge, Circle, FancyArrowPatch
from maps import MAPA

H, W = len(MAPA), len(MAPA[0])
WALL, BG, PELLET, PAC, GHOST = "#1b3a8c", "#0b0f1f", "#f2e3c0", "#ffd400", "#ff4d4d"
INK = "#e8e8e8"

def draw_map(ax, pac=None, ghost=None, pac_dir=(0, 1), pellets=True):
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Rectangle((0, 0), W, H, color=BG, zorder=0))
    pr, pc = pac; gr, gc = ghost
    for r in range(H):
        for c in range(W):
            ch = MAPA[r][c]
            if ch == "#":
                ax.add_patch(Rectangle((c + .06, r + .06), .88, .88, color=WALL, zorder=1))
            elif ch == "." and pellets and (r, c) != (pr, pc):
                ax.add_patch(Circle((c + .5, r + .5), .09, color=PELLET, zorder=2))
    # Pac-Man (boca hacia pac_dir)
    ang = {(0, 1): 0, (1, 0): 90, (0, -1): 180, (-1, 0): 270}[pac_dir]
    ax.add_patch(Wedge((pc + .5, pr + .5), .42, ang + 30, ang + 330, color=PAC, zorder=4))
    # fantasma
    x, y = gc + .5, gr + .5
    ax.add_patch(Wedge((x, y - .02), .42, 180, 360, color=GHOST, zorder=4))
    ax.add_patch(Rectangle((x - .42, y - .02), .84, .4, color=GHOST, zorder=4))
    for dx in (-.16, .16):
        ax.add_patch(Circle((x + dx, y - .1), .1, color="white", zorder=5))
        ax.add_patch(Circle((x + dx, y - .1), .045, color="#1b3a8c", zorder=6))

def arrow(ax, a, b, color="#ffffff", ls="-", lw=2.4, alpha=1):
    ax.add_patch(FancyArrowPatch((a[1] + .5, a[0] + .5), (b[1] + .5, b[0] + .5),
                 arrowstyle="-|>", mutation_scale=16, color=color, lw=lw, ls=ls,
                 alpha=alpha, zorder=7, shrinkA=9, shrinkB=9))

# ---------- Figura 1: el mapa con leyenda ----------
fig, ax = plt.subplots(figsize=(8, 8.2), facecolor=BG)
draw_map(ax, pac=(1, 1), ghost=(5, 5))
ax.set_ylim(H + 1.9, 0)
ly = H + 0.95
items = [("pac", 0.0, "Pac-Man (agente)"), ("ghost", 3.55, "Fantasma"), ("pellet", 5.9, "Bolita (+1)"), ("wall", 8.5, "Pared")]
for kind, x0, label in items:
    cx, cy = x0 + .4, ly
    if kind == "pac":
        ax.add_patch(Wedge((cx, cy), .36, 30, 330, color=PAC, zorder=4))
    elif kind == "ghost":
        ax.add_patch(Wedge((cx, cy - .02), .36, 180, 360, color=GHOST, zorder=4))
        ax.add_patch(Rectangle((cx - .36, cy - .02), .72, .34, color=GHOST, zorder=4))
    elif kind == "pellet":
        ax.add_patch(Circle((cx, cy), .09, color=PELLET, zorder=4))
    else:
        ax.add_patch(Rectangle((cx - .3, cy - .3), .6, .6, color=WALL, zorder=4))
    ax.text(cx + .5, cy, label, color=INK, fontsize=11, ha="left", va="center")
ax.text(W / 2, H + 1.75, "Grilla de 9×11 · 40 bolitas · 1 fantasma · 100 pasos por episodio", color="#aaa", fontsize=11, ha="center", va="center")
fig.savefig(os.path.join(HERE, "pacman_mapa.png"), dpi=170, facecolor=BG, bbox_inches="tight", pad_inches=0.25)
plt.close(fig)

# ---------- Figura 2: los cuatro fantasmas ----------
pac, gh = (3, 3), (5, 5)
fig, axes = plt.subplots(1, 4, figsize=(17, 5.4), facecolor=BG)
titles = [("chaser", "Persigue: va hacia Pac-Man\npor el camino más corto\n(prob. 0.7; si no, al azar)"),
          ("ambusher", "Embosca: apunta 3 celdas\nadelante de Pac-Man\npara interceptarlo"),
          ("patrol", "Lejos (>4 celdas): persigue\nCerca: se repliega\na una esquina"),
          ("random", "Camina al azar,\nevitando volver\npor donde vino")]
for ax, (name, desc) in zip(axes, titles):
    draw_map(ax, pac=pac, ghost=gh, pac_dir=(0, 1))
    ax.set_title(name, color="white", fontsize=17, fontweight="bold", pad=10)
    ax.text(W / 2, H + 0.35, desc, color=INK, fontsize=11.5, ha="center", va="top")
a_c, a_a, a_p, a_r = axes
arrow(a_c, gh, pac, color="#ff9a9a")
# ambusher: objetivo 3 celdas adelante en la dirección de Pac-Man
tgt = (3, 6)
arrow(a_a, pac, tgt, color=PAC, ls="--", lw=1.8)
a_a.text(tgt[1] + .5, tgt[0] + .5, "✕", color="white", fontsize=20, ha="center", va="center", zorder=8, fontweight="bold")
arrow(a_a, gh, tgt, color="#ff9a9a")
# patrol: perseguir (lejos) o esquina (cerca)
arrow(a_p, gh, pac, color="#ff9a9a")
arrow(a_p, gh, (7, 9), color="#9ad0ff", ls="--")
bb = dict(boxstyle="round,pad=0.2", fc=BG, ec="none", alpha=0.9)
a_p.text(4.15, 4.55, "lejos", color="#ff9a9a", fontsize=10.5, ha="center", va="center", zorder=9, bbox=bb)
a_p.text(7.5, 6.5, "cerca", color="#9ad0ff", fontsize=10.5, ha="center", va="center", zorder=9, bbox=bb)
a_p.text(9.5, 8.5, "esquina", color="#9ad0ff", fontsize=10, ha="center", va="center", zorder=9, bbox=bb)
# random: varias flechas
walk = [gh, (6, 5), (7, 5), (7, 6), (7, 7)]
xs = [c + .5 for r, c in walk]; ys = [r + .5 for r, c in walk]
a_r.plot(xs[:-1], ys[:-1], color="#c9c9c9", ls="--", lw=1.8, zorder=7)
a_r.add_patch(FancyArrowPatch((xs[-2], ys[-2]), (xs[-1], ys[-1]), arrowstyle="-|>", mutation_scale=16,
              color="#c9c9c9", lw=1.8, ls="--", zorder=7, shrinkA=0, shrinkB=0))
a_r.text(8.2, 7.5, "?", color="#c9c9c9", fontsize=20, ha="center", va="center", zorder=9)
fig.text(0.5, 0.005, "Esquemas ilustrativos (las flechas son direcciones, no caminos exactos).  Entrenamos solo contra chaser y evaluamos contra los cuatro.",
         color="#aaa", fontsize=10.5, ha="center", va="bottom")
fig.subplots_adjust(wspace=0.04, bottom=0.12, top=0.88)
fig.savefig(os.path.join(HERE, "pacman_fantasmas.png"), dpi=150, facecolor=BG, bbox_inches="tight", pad_inches=0.25)
plt.close(fig)
