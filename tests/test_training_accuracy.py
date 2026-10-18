"""Deterministic regression for fixed-point SGD drift across FL rounds."""

import unittest

import numpy as np

from src.data.partitions import iid_partition
from src.data.synthetic_images import make_synthetic_image_classification
from src.models.fixedpoint_cnn import FixedPointCNN, quantize_images


class TrainingAccuracyTests(unittest.TestCase):
    def test_noisy_federated_training_keeps_later_rounds_useful(self):
        """Small signed gradients must not accumulate one-sided SGD rounding.

        Hold data, initialization, schedules, and accepted clients fixed so this
        tests the optimizer rather than unpredictable audit sampling. The seven
        honest clients reproduce the local workload behind the reported later
        round degradation. No proof generation or saved artifacts are needed.
        Accuracy may fluctuate between rounds; only broad final quality and
        improvement over the first round are required.
        """
        split = make_synthetic_image_classification(
            train_samples=2000, test_samples=600, image_size=4, num_classes=2,
            seed=7, noise_scale=1.1, prototype_strength=0.65,
        )
        train_x = quantize_images(split.x_train)
        test_x = quantize_images(split.x_test)
        # Use the original ten-way split but aggregate the seven honest clients.
        clients = iid_partition(train_x, split.y_train, num_clients=10, seed=7)[:7]
        model = FixedPointCNN(seed=7)
        metrics = []
        for round_index in range(1, 9):
            initial = model.get_flat_params()
            updates = []
            for client in clients:
                local = FixedPointCNN(params=initial)
                local.train(
                    client.x, client.y, epochs=1,
                    rng=np.random.default_rng(7 + round_index * 1000 + client.client_id),
                )
                updates.append((local.get_flat_params(), client.sample_count))
            count = sum(weight for _, weight in updates)
            # Match the runner's weighted integer FedAvg, including floor rounding.
            model.set_flat_params([
                sum(params[i] * weight for params, weight in updates) // count
                for i in range(20)
            ])
            metrics.append(model.evaluate(test_x, split.y_test))

        final_loss, final_accuracy = metrics[-1]
        self.assertGreaterEqual(final_accuracy, 0.70)
        self.assertLessEqual(final_loss, 0.19)
        self.assertGreaterEqual(final_accuracy - metrics[0][1], 0.08)


if __name__ == "__main__":
    unittest.main()
