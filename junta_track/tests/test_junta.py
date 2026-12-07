import random
import unittest

from junta.h import j_pairs, margin_stats, new_specs
from junta.learners import binary_search, estimated_cost, influence, learn_from_samples, learn_junta, uniform
from junta.oracles import Synthetic
from junta.prompts import make_spec, make_specs, render_prompt, swapped


class TestPrompts(unittest.TestCase):
    def test_placement(self):
        spec = make_spec(128, 2, "back")
        self.assertTrue(all(j >= 84 for j in spec.J))
        self.assertEqual(len(set(spec.names)), 128)

    def test_prompt(self):
        # the example in Figure 1
        spec = make_spec(8, 0, "front")
        self.assertEqual(spec.J, (0, 6, 7))
        prompt = render_prompt(spec, (1, 0, 0, 1, 0, 0, 0, 0))
        self.assertIn("- the ivory sensor is active: true", prompt)
        self.assertIn("- the coral pump is active: false", prompt)

    def test_swapped(self):
        spec = make_spec(8, 0, "front")
        prompt = swapped(spec, (0,) * 8)
        self.assertIn("Return 0 exactly when", prompt)
        self.assertIn("Return 1 otherwise.", prompt)


class TestLearner(unittest.TestCase):
    def test_binary_search(self):
        f = Synthetic(make_spec(128, 0, "front"))
        rng = random.Random(1)
        x, y = uniform(128, rng), uniform(128, rng)
        while f(x) == f(y):
            x, y = uniform(128, rng), uniform(128, rng)
        i, (u, v), queries = binary_search(f, x, y)
        self.assertIn(i, f.spec.J)
        self.assertNotEqual(f(u), f(v))
        self.assertEqual([k for k in range(128) if u[k] != v[k]], [i])
        self.assertLessEqual(queries, 7)

    def test_clean(self):
        for n in (8, 32, 128):
            for spec in make_specs(n, 3):
                learned = learn_junta(Synthetic(spec), n, random.Random(spec.function_id))
                self.assertEqual(sorted(learned.S), list(spec.J))
                self.assertEqual(learned.stop_queries, 94)

    def test_leak(self):
        spec = make_spec(32, 1, "middle")
        learned = learn_junta(Synthetic(spec, leak=0), 32, random.Random(3))
        self.assertEqual(sorted(learned.S), [0, *spec.J])

    def test_influence(self):
        spec = make_spec(32, 0, "front")
        self.assertEqual(influence(Synthetic(spec), 32, spec.J, 300, random.Random(0)), 0)
        leak = influence(Synthetic(spec, leak=31), 32, spec.J, 5000, random.Random(1))
        self.assertAlmostEqual(leak, 3 / 16, delta=0.02)

    def test_estimated_cost(self):
        self.assertAlmostEqual(estimated_cost(8), 22.7, places=1)
        self.assertAlmostEqual(estimated_cost(128), 35.3, places=1)

    def test_samples(self):
        f = Synthetic(make_spec(32, 2, "back"))
        rng = random.Random(0)
        xs = [uniform(32, rng) for _ in range(200)]
        S, _ = learn_from_samples(xs, [f(x) for x in xs])
        self.assertEqual(S, f.spec.J)


class FakeMargin:
    def __init__(self, spec, mu):
        self.spec, self.mu = spec, mu

    def margin(self, x):
        return int(self.mu(x) > 0), self.mu(x)


class TestRJ(unittest.TestCase):
    def r(self, mu):
        spec = new_specs(32)[0]
        return margin_stats(FakeMargin(spec, lambda x: mu(spec, x)), j_pairs(spec, "test"))["R"]

    def test_depends_on_J(self):
        self.assertAlmostEqual(self.r(lambda spec, x: 2 * spec.k(x) - 3), 0)

    def test_depends_on_distractors(self):
        self.assertAlmostEqual(self.r(lambda spec, x: sum(x) - spec.k(x)), 1, delta=0.2)

    def test_constant(self):
        self.assertIsNone(self.r(lambda spec, x: 9.0))


if __name__ == "__main__":
    unittest.main()
