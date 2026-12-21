"""Полный факторный эксперимент. Пример: python sweep.py --jobs 4"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from stage2 import measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key, values in dict(dx=[-.1, 0., .1], dy=[-.1, 0., .1],
                            radius=[.02, .03, .04], mass=[.03, .05, .08]).items():
        parser.add_argument("--"+key, nargs="+", type=float, default=values)
    parser.add_argument("--flight", type=float)
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1]/"output"/"stage2_v2"/"sweep")
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cases = list(product(a.dx, a.dy, a.radius, a.mass, [a.cycles], [a.flight]))
    with ProcessPoolExecutor(a.jobs) as pool, (a.out/"results.csv").open("w", newline="") as f:
        for i, row in enumerate(pool.map(measure, cases), 1):
            if i == 1:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(f"{i}/{len(cases)}   {row['caught']}/{row['planned']}", flush=True)
    from plot_stage2 import plot
    plot(a.out)


if __name__ == "__main__":
    main()
