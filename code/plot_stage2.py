import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(folder):
    with (folder/"results.csv").open() as f:
        rows = list(csv.DictReader(f))
    count = sum(int(r["complete"]) for r in rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.3))
    fig.subplots_adjust(left=.09, right=.98, top=.74, bottom=.19, wspace=.34)
    fig.text(.05, .91, "Устойчивость жонглирования", fontsize=20, weight="bold", color="#162f43")
    fig.text(.05, .84, f"Все {rows[0]['planned']} передач выполнены в {count} из {len(rows)} сценариев", fontsize=13)
    for ax, x, y, scale, title, xlabel, ylabel in [
        (axes[0], "dx_m", "dy_m", 100, "Положение опоры B", "Смещение X, см", "Смещение Y, см"),
        (axes[1], "radius_mm", "mass_g", 1, "Параметры мяча", "Радиус, мм", "Масса, г")]:
        xs, ys = [sorted({float(r[key]) for r in rows}) for key in (x, y)]
        grid = np.zeros((len(ys), len(xs)))
        for i, v in enumerate(ys):
            for j, u in enumerate(xs):
                group = [int(r["complete"]) for r in rows if float(r[x]) == u and float(r[y]) == v]
                grid[i,j] = np.mean(group)
                ax.text(j, i, f"{sum(group)} / {len(group)}", ha="center", va="center",
                        color="white" if grid[i,j] > .6 else "#162f43", fontsize=13, weight="bold")
        ax.imshow(grid, origin="lower", cmap="PuBuGn", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(xs)), [f"{u*scale:g}" for u in xs])
        ax.set_yticks(range(len(ys)), [f"{v*scale:g}" for v in ys])
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.set_title(title, pad=10, weight="bold")
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.05, .035, "В ячейках указано число полных серий из всех сочетаний двух остальных параметров.", fontsize=10)
    fig.savefig(folder/"summary.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(__file__).resolve().parents[1]/"output"/"stage2_v2"/"sweep")
