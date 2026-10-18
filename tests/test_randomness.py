"""Security-sensitive sampling properties without flaky frequency assertions."""

import unittest

import numpy as np

from src.defenses.randomness import SecureGenerator


class SecureGeneratorTests(unittest.TestCase):
    def test_distinct_challenge_ids_and_zero_weight_exclusion(self):
        generator = SecureGenerator()
        selected = generator.choice(5, 3, replace=False, p=[0.2, 0, 0.3, 0, 0.5])
        self.assertEqual(set(selected.tolist()), {0, 2, 4})
        self.assertEqual(generator.choice([9, 10], p=[0, 1]), 10)
        self.assertEqual(set(generator.choice(["conv", "fc"], 2, replace=False)), {"conv", "fc"})

    def test_weighted_draw_reconditions_on_remaining_population(self):
        class Draws:
            def __init__(self):
                self.values = iter([0.55, 0.8])

            def random(self):
                return next(self.values)

        generator = SecureGenerator()
        generator._rng = Draws()
        # First B has interval [.5,.8). Once B is removed, C has interval
        # [5/7,1), so a subsequent .8 draw selects C, not A.
        self.assertEqual(generator.choice(["A", "B", "C"], 2, replace=False, p=[.5, .3, .2]).tolist(), ["B", "C"])

    def test_zero_draw_skips_zero_probability_prefix(self):
        class ZeroDraw:
            def random(self):
                return 0.0

        generator = SecureGenerator()
        generator._rng = ZeroDraw()
        self.assertEqual(generator.choice([7, 8, 9], p=[0, 1, 0]), 8)

    def test_integer_bounds_permutation_and_empty_sample(self):
        generator = SecureGenerator()
        self.assertTrue(all(-3 <= generator.integers(-3, 4) < 4 for _ in range(30)))
        self.assertTrue(all(0 <= generator.integers(4) < 4 for _ in range(30)))
        self.assertEqual(sorted(generator.permutation(17).tolist()), list(range(17)))
        source = np.asarray([4, 5, 6])
        self.assertEqual(sorted(generator.permutation(source).tolist()), [4, 5, 6])
        self.assertEqual(source.tolist(), [4, 5, 6])
        self.assertEqual(generator.choice(0, size=0).shape, (0,))
        self.assertEqual(generator.choice(3, size=(2, 0)).shape, (2, 0))

    def test_invalid_distributions_cannot_silently_change_audit_policy(self):
        generator = SecureGenerator()
        for probabilities in ([0, 0], [-1, 2], [float("nan"), 1], [float("inf"), 0], [2, 3], [1e308, 1e308], [1]):
            with self.assertRaises(ValueError):
                generator.choice(2, p=probabilities)
        with self.assertRaises(ValueError):
            generator.choice(3, size=2, replace=False, p=[0, 1, 0])
        with self.assertRaises(ValueError):
            generator.choice(1, size=2, replace=False)
        with self.assertRaises(ValueError):
            generator.integers(5, 5)
        with self.assertRaises(TypeError):
            SecureGenerator(seed=7)


if __name__ == "__main__":
    unittest.main()
