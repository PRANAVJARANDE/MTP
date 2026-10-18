"""Checks for the paper's layer, client, and sample selection policies."""

import unittest

import numpy as np

from src.defenses.layer_selection import layer_importance_from_gradients, select_layers
from src.defenses.randomness import SecureGenerator
from src.defenses.sampling import VerificationSampler, select_sample_ids


class LayerSelectionTests(unittest.TestCase):
    def test_weights_and_biases_share_one_euclidean_layer_norm(self):
        importance = layer_importance_from_gradients({
            "conv_w": np.array([3.0]), "conv_b": np.array([4.0]),
            "fc_w": np.array([12.0]), "fc_b": np.array([0.0]),
        })
        self.assertEqual(set(importance), {"conv", "fc"})
        self.assertAlmostEqual(importance["conv"], 5.0 / 17.0)
        self.assertAlmostEqual(importance["fc"], 12.0 / 17.0)

    def test_strict_threshold_and_nonempty_fallback(self):
        self.assertEqual(select_layers({"conv": 0.25, "fc": 0.75}, 0.25), ["fc"])
        self.assertEqual(select_layers({"conv": 0.25, "fc": 0.75}, 0.99), ["fc"])
        self.assertEqual(select_layers({"fc": 0.0, "conv": 0.0}, 0.0), ["conv"])

    def test_zero_gradients_and_large_finite_values(self):
        zeros = layer_importance_from_gradients({"conv_w": np.zeros(3), "fc_b": np.zeros(2)})
        self.assertEqual(zeros, {"conv": 0.0, "fc": 0.0})
        large = layer_importance_from_gradients({"a": np.array([1e308]), "b": np.array([1e308])})
        self.assertEqual(large, {"a": 0.5, "b": 0.5})

    def test_explicit_groups_must_partition_tensors(self):
        tensors = {"w": np.array([3.0]), "b": np.array([4.0])}
        self.assertEqual(layer_importance_from_gradients(tensors, {"dense": ("w", "b")}), {"dense": 1.0})
        for groups in ({"a": ("w",)}, {"a": ("w", "b"), "b": ("b",)}, {"a": ("missing",)}):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                layer_importance_from_gradients(tensors, groups)

    def test_invalid_layer_inputs_are_rejected(self):
        for gradients in ({}, {"conv_w": np.array([np.nan])}, {"conv_w": np.array([np.inf])}):
            with self.subTest(gradients=gradients), self.assertRaises(ValueError):
                layer_importance_from_gradients(gradients)
        for importance, threshold, top_k in (({}, 0.1, 1), ({"conv": -0.1}, 0.1, 1), ({"conv": 1.0}, float("nan"), 1), ({"conv": 1.0}, 0.1, 0)):
            with self.subTest(importance=importance), self.assertRaises(ValueError):
                select_layers(importance, threshold, top_k)


class VerificationSamplingTests(unittest.TestCase):
    def test_first_round_is_seeded_uniform_and_ignores_anomaly_order(self):
        first = VerificationSampler(4, 2, seed=18)
        second = VerificationSampler(4, 2, seed=18)
        chosen, probabilities = first.select({0: 1e10, 1: 1.0, 2: 0.0, 3: 0.0}, round_index=1)
        other, other_probabilities = second.select({3: 1.0, 2: 2.0, 1: 3.0, 0: 4.0}, round_index=1)
        self.assertEqual(chosen, other)
        self.assertEqual(probabilities, {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25})
        self.assertEqual(probabilities, other_probabilities)
        self.assertEqual(len(set(chosen)), 2)

    def test_weighted_sampling_is_random_and_favors_larger_scores(self):
        sampler = VerificationSampler(2, 1, seed=71)
        selections = [sampler.select({0: 1.0, 1: 9.0}, round_index=2)[0][0] for _ in range(500)]
        self.assertGreater(selections.count(1), 400)
        self.assertGreater(selections.count(0), 0)

    def test_seed_reproduces_multiple_weighted_rounds_without_replacement(self):
        first = VerificationSampler(5, 3, seed=33)
        second = VerificationSampler(5, 3, seed=33)
        for round_index in range(1, 6):
            chosen, probabilities = first.select({i: float(i) for i in range(5)}, round_index=round_index)
            other, _ = second.select({i: float(i) for i in reversed(range(5))}, round_index=round_index)
            self.assertEqual(chosen, other)
            self.assertEqual(len(set(chosen)), 3)
            self.assertAlmostEqual(sum(probabilities.values()), 1.0)

    def test_pass_decay_is_persistent_and_changes_next_round_weights(self):
        sampler = VerificationSampler(2, 1, pass_probability_decay=0.5)
        sampler.update_after_verification({0: True})
        sampler.update_after_verification({0: True})
        _, probabilities = sampler.select({0: 1.0, 1: 1.0}, round_index=2)
        self.assertEqual(sampler.probability_multipliers[0], 0.25)
        self.assertAlmostEqual(probabilities[0], 0.2)
        self.assertAlmostEqual(probabilities[1], 0.8)

    def test_failures_are_forced_even_above_budget_and_success_releases(self):
        sampler = VerificationSampler(4, 1)
        sampler.update_after_verification({0: False, 2: False})
        chosen, _ = sampler.select({0: 0.0, 1: 100.0, 2: 0.0, 3: 100.0}, round_index=2)
        self.assertEqual(chosen, [0, 2])
        sampler.update_after_verification({0: True})
        self.assertEqual(sampler.forced_clients, {2})
        chosen, _ = sampler.select({0: 0.0, 1: 100.0, 2: 0.0, 3: 100.0}, round_index=3)
        self.assertEqual(chosen, [2])

    def test_zero_scores_and_eligible_subset(self):
        sampler = VerificationSampler(5, 4)
        chosen, probabilities = sampler.select({1: 0.0, 4: 0.0}, round_index=2)
        self.assertEqual(chosen, [1, 4])
        self.assertEqual(probabilities, {1: 0.5, 4: 0.5})
        self.assertEqual(sampler.select({}, round_index=3), ([], {}))

    def test_invalid_scores_and_nonboolean_results_do_not_mutate_policy(self):
        sampler = VerificationSampler(2, 1)
        for scores in ({2: 1.0}, {0: -1.0}, {0: float("inf")}, {0: float("nan")}):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                sampler.select(scores)
        with self.assertRaises(ValueError):
            sampler.update_after_verification({0: False, 1: "passed"})
        self.assertEqual(sampler.forced_clients, set())

    def test_secure_generator_supports_weighted_unique_and_forced_client_selection(self):
        sampler = VerificationSampler(5, 3)
        sampler.update_after_verification({2: False})
        scores = {client_id: float(client_id) for client_id in range(5)}
        for _ in range(5):
            selected, probabilities = sampler.select(scores, round_index=2, rng=SecureGenerator())
            self.assertEqual(len(selected), 3)
            self.assertEqual(len(set(selected)), 3)
            self.assertIn(2, selected)
            self.assertTrue(set(selected).issubset(scores))
            self.assertAlmostEqual(sum(probabilities.values()), 1.0)


class SampleSelectionTests(unittest.TestCase):
    def test_random_sample_ids_are_seeded_distinct_and_not_always_a_prefix(self):
        first = select_sample_ids(100, 6, np.random.default_rng(7))
        second = select_sample_ids(100, 6, np.random.default_rng(7))
        self.assertEqual(first, second)
        self.assertEqual(len(set(first)), 6)
        self.assertNotEqual(first, list(range(6)))
        self.assertTrue(all(0 <= sample_id < 100 for sample_id in first))

    def test_sample_request_is_capped_at_available_data(self):
        self.assertEqual(select_sample_ids(3, 9, np.random.default_rng(7)), [0, 1, 2])

    def test_secure_generator_samples_valid_unique_ids_and_caps_requests(self):
        selected = select_sample_ids(20, 7, SecureGenerator())
        self.assertEqual(len(selected), 7)
        self.assertEqual(len(set(selected)), 7)
        self.assertTrue(all(0 <= sample_id < 20 for sample_id in selected))
        self.assertEqual(select_sample_ids(3, 9, SecureGenerator()), [0, 1, 2])

    def test_invalid_sample_counts_are_rejected(self):
        for count, requested in ((0, 1), (1, 0), (-1, 1), (1, -1), (True, 1)):
            with self.subTest(count=count, requested=requested), self.assertRaises(ValueError):
                select_sample_ids(count, requested, np.random.default_rng(7))


if __name__ == "__main__":
    unittest.main()
