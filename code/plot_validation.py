"""Сравнение одинаковых сценариев до и после настройки."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1]/"output"/"stage2_v2"


def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def plot():
    runs = read("runs.csv")
    transfers = {(r["id"], r["transfer"]): r for r in read("transfers.csv")}
    keys = ("dx_m", "dy_m", "radius_mm", "mass_g")
    labels, before, after = [], [], []
    for old in (r for r in runs if r["group"] == "failure_v1"):
        new = next(r for r in runs if r["group"] == "grid" and all(old[k] == r[k] for k in keys))
        idx = str(int(old["caught"])+1)
        labels.append(f"{100*float(old['dx_m']):+.0f}, {100*float(old['dy_m']):+.0f} см   ·   {float(old['mass_g']):g} г")
        for row, target in [(old, before), (new, after)]:
            target.append(abs(float(transfers[row["id"], idx]["lateral_mm"])))
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5))
    fig.subplots_adjust(left=.15, right=.97, top=.76, bottom=.27, wspace=.38)
    fig.text(.035, .91, "Как изменились ловля и устойчивость серии", weight="bold", fontsize=19)
    a.set_title("Смещение мяча от оси чашки, мм", pad=14)
    b.set_title("Полные серии при движении B", pad=14)
    for offset, color, data, name, group, timing in [
            (-.18, "#bc5938", before, "Полёт 0,40 с", "late_noisy", "За 80 мс"),
            (.18, "#08786a", after, "Полёт 0,43 с", "noisy", "За 140 мс")]:
        bars = a.barh(np.arange(4)+offset, data, .32, color=color, label=name)
        a.bar_label(bars, fmt="%.1f", padding=3)
        counts = [sum(int(r["complete"]) for r in runs if r["group"] == group
                      and int(r["seed"]) < 5 and float(r["radius_mm"]) == radius)
                  for radius in (20, 30, 40)]
        bars = b.bar(np.arange(3)+offset, counts, .32, color=color, label=timing)
        b.bar_label(bars, fmt="%d/5", padding=3)
    a.set_yticks(range(4), labels)
    a.invert_yaxis()
    a.set_xlim(0, 130)
    b.set_xticks(range(3), ["20 мм", "30 мм", "40 мм"])
    b.set_ylim(0, 5.8)
    for ax in (a, b):
        ax.spines[["right", "top"]].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2, frameon=False)
    fig.text(.035, .05, "Слева — первый контакт на проблемной передаче. Справа — пересчёт до ловли при задержке 20 мс и шуме, seed 0–4.", fontsize=10)
    fig.savefig(OUT/"comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot()
