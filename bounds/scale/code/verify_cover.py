"""Cross-check the vertex-cover optimization against full graph enumeration."""
import numpy as np

from cover import solve
from exact_alignment import audit


def main():
    rng = np.random.default_rng(6822)
    counts = {}
    for width in (3, 4):
        count = 0
        while count < 96:
            x_begin = rng.integers(-4, 5, width)
            y_begin = rng.integers(-4, 5, width)
            x = [(int(t), int(t+d)) for t,d in zip(x_begin, rng.integers(0, 6, width))]
            y = [(int(t), int(t+d)) for t,d in zip(y_begin, rng.integers(0, 6, width))]
            a, b = sorted(map(int, rng.integers(-5, 6, 2)))
            _, minimum, _, complete, _, _ = audit(x, y, a, b, state_budget=3000)
            if not complete:
                continue
            assert solve(x, y, a, b)[:3] == (minimum, minimum, True)
            count += 1
        counts[width] = count
    print(f"Feasible-graph cross-checks passed: {counts}")


if __name__ == "__main__":
    main()
