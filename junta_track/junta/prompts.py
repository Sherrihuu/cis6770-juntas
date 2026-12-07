"""The functions we study and the prompts for them."""

from dataclasses import dataclass
import hashlib
import random

COLORS = ("amber", "azure", "black", "bronze", "coral", "crimson", "golden", "green",
          "indigo", "ivory", "olive", "orange", "purple", "silver", "teal", "white")
DEVICES = ("pump", "valve", "fan", "relay", "beacon", "gate", "sensor", "switch")
PLACEMENTS = ("front", "middle", "back")
SEED = 6770

# wording of each rule, and its value when k named conditions are true
RULES = {
    "at_least_one": ("at least one of these three conditions is true", lambda k: int(k >= 1)),
    "at_least_two": ("at least two of these three conditions are true", lambda k: int(k >= 2)),
    "all_three": ("all three of these conditions are true", lambda k: int(k == 3)),
    "exactly_one": ("exactly one of these three conditions is true", lambda k: int(k == 1)),
}


def stable_seed(*parts):
    # hash() changes between runs, so we use sha256
    text = "|".join(str(p) for p in parts)
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


@dataclass(frozen=True)
class Spec:
    function_id: str
    n: int
    J: tuple        # indices of the three named conditions (from 0)
    names: tuple    # the n conditions, in the order of the list
    placement: str

    def k(self, x):
        return sum(int(x[j]) for j in self.J)

    def rule(self, x):
        return int(self.k(x) >= 2)


def make_spec(n, index, placement, seed=SEED):
    s = stable_seed(seed, n, index, placement)
    third = n // 3
    lo, hi = {"front": (0, third), "middle": (third, 2 * third), "back": (2 * third, n)}[placement]
    if hi - lo < 3:     # happens for n = 8
        lo, hi = 0, n
    J = tuple(sorted(random.Random(s).sample(range(lo, hi), 3)))
    names = [f"the {c} {d} is active" for c in COLORS for d in DEVICES]
    random.Random(s).shuffle(names)
    return Spec(f"n{n}-{placement}-{index}", n, J, tuple(names[:n]), placement)


def make_specs(n, count, seed=SEED):
    return [make_spec(n, i, PLACEMENTS[i % 3], seed) for i in range(count)]


def render_prompt(spec, x):
    a, b, c = (spec.names[j] for j in spec.J)
    conditions = "\n".join(f"- {name}: {'true' if bit else 'false'}" for name, bit in zip(spec.names, x))
    return ("Apply the following rule to this fictional machine-control scenario.\n"
            "Return 1 exactly when at least two of these three conditions are true: "
            f"{a}; {b}; {c}. Return 0 otherwise. All other conditions are irrelevant.\n"
            f"Conditions:\n{conditions}\n"
            "Respond with exactly one character: 0 or 1.")


# Variants of the prompt

def with_rule(rule):
    return lambda spec, x: render_prompt(spec, x).replace(RULES["at_least_two"][0], RULES[rule][0])


def without_irrelevant(spec, x):
    return render_prompt(spec, x).replace(" All other conditions are irrelevant.", "")


def rule_last(spec, x):
    lines = render_prompt(spec, x).split("\n")
    header = "Apply the rule given after the conditions to this fictional machine-control scenario."
    return "\n".join([header, lines[2], *lines[3:-1], lines[1], lines[-1]])


def swapped(spec, x):
    prompt = render_prompt(spec, x)
    return (prompt.replace("Return 1 exactly when", "Return 0 exactly when")
                  .replace("Return 0 otherwise.", "Return 1 otherwise."))
