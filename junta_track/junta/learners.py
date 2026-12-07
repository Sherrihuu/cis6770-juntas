"""The learner (Algorithm 1), the influence estimate, and the learner with sample access."""

from dataclasses import dataclass, field
from itertools import combinations, product
import math

import numpy as np


def uniform(n, rng):
    return tuple(rng.getrandbits(1) for _ in range(n))


def pair(n, S, rng):
    """An S-pair: two random inputs which agree on S."""
    x = uniform(n, rng)
    return x, tuple(x[i] if i in S else rng.getrandbits(1) for i in range(n))


def influence(f, n, S, m, rng):
    """The fraction of m random S-pairs that disagree."""
    disagree = 0
    for _ in range(m):
        x, y = pair(n, S, rng)
        disagree += f(x) != f(y)
    return disagree / m


def binary_search(f, x, y):
    """Given f(x) != f(y), returns a relevant variable, a witness for it, and the number of queries."""
    fx = f(x)
    diff = [i for i in range(len(x)) if x[i] != y[i]]
    queries = 0
    while len(diff) > 1:
        half = diff[:len(diff) // 2]
        z = tuple(y[i] if i in half else x[i] for i in range(len(x)))
        queries += 1
        if f(z) != fx:
            y, diff = z, half
        else:
            x, diff = z, diff[len(diff) // 2:]
    return diff[0], (x, y), queries


@dataclass
class Learned:
    S: list = field(default_factory=list)
    witnesses: list = field(default_factory=list)
    table: dict = field(default_factory=dict)
    find_queries: int = 0       # up to the last variable found
    stop_queries: int = 0       # after the last variable found
    too_many: bool = False      # found more than k_max variables

    def queries(self):
        return self.find_queries + self.stop_queries + len(self.table)

    def predict(self, x):
        return self.table[tuple(x[i] for i in self.S)]


def learn_junta(f, n, rng, eps=0.05, delta=0.1, k_max=6):
    res = Learned()
    m = math.ceil(math.log(1 / delta) / eps)
    agree, queries = 0, 0
    while agree < m:
        x, y = pair(n, set(res.S), rng)
        queries += 2
        if f(x) == f(y):
            agree += 1
            continue
        i, witness, q = binary_search(f, x, y)
        res.S.append(i)
        res.witnesses.append(witness)
        res.find_queries += queries + q
        agree, queries = 0, 0
        if len(res.S) > k_max:
            res.too_many = True
            break
    res.stop_queries = queries

    for a in product((0, 1), repeat=len(res.S)):
        z = list(uniform(n, rng))
        for i, bit in zip(res.S, a):
            z[i] = bit
        res.table[a] = f(tuple(z))
    return res


def estimated_cost(n):
    """C_MAJ(n) from section 3.3."""
    return 52 / 3 + sum(math.log2((n - j) / 2) for j in range(3))


def learn_from_samples(xs, ys):
    """The 3-junta that makes the fewest mistakes on the samples, by trying all triples."""
    X, y = np.array(xs), np.array(ys)
    n = X.shape[1]
    best, best_errors = None, len(y) + 1
    for a, b in combinations(range(n - 1), 2):
        # all triples (a, b, c) with c > b at once
        cells = 4 * X[:, [a]] + 2 * X[:, [b]] + X[:, b + 1:]
        errors = 0
        for cell in range(8):
            inside = cells == cell
            ones = (inside & (y[:, None] == 1)).sum(0)
            errors = errors + np.minimum(ones, inside.sum(0) - ones)
        c = int(errors.argmin())
        if errors[c] < best_errors:
            best, best_errors = (a, b, b + 1 + c), errors[c]
    table = {}
    for cell in product((0, 1), repeat=3):
        answers = [v for x, v in zip(xs, ys) if tuple(x[i] for i in best) == cell]
        table[cell] = int(2 * sum(answers) > len(answers))
    return best, table
