import csv
from pathlib import Path
import random
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def bootstrap(values, draws=3000, seed=6770):
    """95% bootstrap interval for the mean. One value per function."""
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def bootstrap_difference(a, b, draws=3000, seed=6770):
    """Same for mean(b) - mean(a), when a and b come from different functions."""
    rng = random.Random(seed)
    d = sorted(mean(rng.choices(b, k=len(b))) - mean(rng.choices(a, k=len(a))) for _ in range(draws))
    return d[int(0.025 * draws)], d[int(0.975 * draws) - 1]


def show(name, values):
    lo, hi = bootstrap(values)
    return f"{name}: {mean(values):.3f} [{lo:.3f}, {hi:.3f}]"


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(folder, lines):
    text = "\n".join(lines) + "\n"
    (folder / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
