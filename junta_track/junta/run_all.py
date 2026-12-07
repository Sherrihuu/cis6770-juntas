"""Section 5 (synthetic functions) and section 6.1 (main experiment)."""

from .run import run
from .stats import RESULTS


def main():
    for kind in ("clean", "leak", "flip"):
        run(kind, [8, 32, 128], 4, RESULTS / f"synthetic-{kind}")
    run("clean", [8, 16, 24, 32, 48, 64, 96, 128], 24, RESULTS / "synthetic-scaling")
    for n in (8, 32, 128):
        run("gemma", [n], 4, RESULTS / f"gemma-main-n{n}")


if __name__ == "__main__":
    main()
