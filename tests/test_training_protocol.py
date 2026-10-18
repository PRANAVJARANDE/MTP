"""Public/private protocol boundary checks, independent of native cryptography.

The adapter below is deterministic test scaffolding for commitments only.
It does not implement cryptographic hiding, proving, verification, or recursion.
The native backend's cryptographic guarantees need separate integration tests.
"""

from dataclasses import FrozenInstanceError, asdict, replace
import hashlib
import json
import unittest

import numpy as np

from src.models.fixedpoint_cnn import FixedPointCNN, PARAMETER_COUNT, VALUE_BOUND
from src.proofs.training_protocol import (
    commit_training,
    make_challenge,
    register_dataset,
    training_schedule,
)


class SerializationCommitmentAdapter:
    """Test-only stable tokens for checking which values the protocol binds."""

    @staticmethod
    def commit_batch(items):
        return tuple("TEST-ONLY:" + hashlib.sha256(json.dumps(
            {"test_domain": "protocol-boundary-unit-tests", **item},
            sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")).hexdigest() for item in items)


class TrainingProtocolTests(unittest.TestCase):
    def setUp(self):
        self.backend = SerializationCommitmentAdapter()
        self.images = np.arange(48, dtype=np.int64).reshape(3, 4, 4) - 24
        self.labels = np.array([0, 1, 0], dtype=np.int64)
        self.private = register_dataset(self.backend, 2, self.images, self.labels)
        self.model = FixedPointCNN(seed=13)
        self.global_params = tuple(self.model.get_flat_params())
        self.schedule = training_schedule(3, 2, seed=311)
        self.traces = self.model.train(
            self.images, self.labels, epochs=2, rng=np.random.default_rng(311),
        )
        self.submission = commit_training(self.backend, self.private, 4, self.traces)

    def challenge(self, **overrides):
        arguments = {
            "global_params": self.global_params,
            "round_index": 4,
            "expected_schedule": self.schedule,
            "selected_layers": ("conv", "fc"),
            "selected_samples": (0, 2),
            "rng": np.random.default_rng(73),
            "nonce": "unit-test-server-nonce",
        }
        submission = overrides.pop("submission", self.submission)
        registration = overrides.pop("registration", self.private.registration)
        arguments.update(overrides)
        return make_challenge(self.backend, registration, submission, **arguments)

    def test_schedule_matches_actual_seeded_training_and_each_epoch_visits_all_samples(self):
        self.assertEqual(self.schedule, tuple(trace.sample_id for trace in self.traces))
        self.assertEqual(self.schedule, training_schedule(3, 2, seed=311))
        self.assertEqual(sorted(self.schedule[:3]), [0, 1, 2])
        self.assertEqual(sorted(self.schedule[3:]), [0, 1, 2])

    def test_challenge_binds_selected_samples_and_committed_checkpoints(self):
        statement, indices = self.challenge()
        self.assertEqual(statement["masks"], [True, True])
        self.assertEqual(len(statement["queue"]), 2)
        for sample_id, index, item in zip((0, 2), indices, statement["queue"]):
            self.assertEqual(self.schedule[index], sample_id)
            self.assertEqual(item, {
                "sample_id": sample_id,
                "step_index": index,
                "data_commit": self.private.registration.commitments[sample_id],
                "before_commit": self.submission.checkpoints[index],
                "after_commit": self.submission.checkpoints[index + 1],
            })

    def test_layer_masks_follow_server_selection(self):
        conv, _ = self.challenge(selected_layers=("conv",))
        fc, _ = self.challenge(selected_layers=("fc",))
        both, _ = self.challenge()
        self.assertEqual(conv["masks"], [True, False])
        self.assertEqual(fc["masks"], [False, True])
        self.assertEqual(len({conv["context"], fc["context"], both["context"]}), 3)

    def test_wrong_client_or_round_cannot_make_server_challenge(self):
        for submission in (
            replace(self.submission, client_id=1),
            replace(self.submission, round_index=3),
        ):
            with self.subTest(submission=submission), self.assertRaisesRegex(ValueError, "client or round"):
                self.challenge(submission=submission)
        with self.assertRaisesRegex(ValueError, "client or round"):
            self.challenge(registration=replace(self.private.registration, client_id=1))
        with self.assertRaisesRegex(ValueError, "client or round"):
            self.challenge(round_index=5)

    def test_changed_global_or_submitted_final_model_is_rejected(self):
        changed_global = list(self.global_params)
        changed_global[0] += 1
        with self.assertRaisesRegex(ValueError, "boundaries"):
            self.challenge(global_params=changed_global)
        changed_final = list(self.submission.final_params)
        changed_final[-1] += 1
        with self.assertRaisesRegex(ValueError, "boundaries"):
            self.challenge(submission=replace(self.submission, final_params=tuple(changed_final)))

    def test_boundary_commitment_substitution_and_wrong_counts_are_rejected(self):
        for boundary in (0, -1):
            commitments = list(self.submission.checkpoints)
            commitments[boundary] = "TEST-ONLY:substituted"
            with self.subTest(boundary=boundary), self.assertRaisesRegex(ValueError, "boundaries"):
                self.challenge(submission=replace(self.submission, checkpoints=tuple(commitments)))
        with self.assertRaisesRegex(ValueError, "checkpoint commitments"):
            self.challenge(submission=replace(self.submission, checkpoints=self.submission.checkpoints[:-1]))
        with self.assertRaisesRegex(ValueError, "parameter count"):
            self.challenge(global_params=self.global_params[:-1])
        with self.assertRaisesRegex(ValueError, "parameter count"):
            self.challenge(submission=replace(self.submission, final_params=(0,) * (PARAMETER_COUNT - 1)))

    def test_schedule_substitution_is_rejected(self):
        changed = list(self.schedule)
        changed[0] = (changed[0] + 1) % 3
        with self.assertRaisesRegex(ValueError, "schedule"):
            self.challenge(submission=replace(self.submission, sample_order=tuple(changed)))
        with self.assertRaisesRegex(ValueError, "schedule"):
            self.challenge(expected_schedule=tuple(reversed(self.schedule)))
        with self.assertRaisesRegex(ValueError, "schedule"):
            self.challenge(submission=replace(self.submission, sample_order=()), expected_schedule=())

    def test_malformed_server_schedule_is_rejected_before_selecting_occurrences(self):
        for schedule in (
            (0, 0, 0, 0, 0, 0),
            (0, 1, 2, 0, 1),
            (0, 1, 3, 0, 1, 2),
            (0, 1, -1, 0, 1, 2),
            (0, 1, 2, 0, 1, True),
            (0, 1, 2, 0, 1, 2.0),
        ):
            with self.subTest(schedule=schedule), self.assertRaises(ValueError):
                self.challenge(
                    submission=replace(self.submission, sample_order=schedule),
                    expected_schedule=schedule,
                )

    def test_noninteger_and_out_of_range_public_models_are_rejected(self):
        for value in (1.0, True, VALUE_BOUND, -VALUE_BOUND - 1):
            global_params = list(self.global_params)
            global_params[0] = value
            with self.subTest(boundary="global", value=value), self.assertRaises(ValueError):
                self.challenge(global_params=global_params)
            final_params = list(self.submission.final_params)
            final_params[0] = value
            with self.subTest(boundary="final", value=value), self.assertRaises(ValueError):
                self.challenge(submission=replace(self.submission, final_params=tuple(final_params)))

    def test_invalid_layer_and_sample_selections_are_rejected(self):
        for layers in ((), ("conv", "conv"), ("fc_w",), ("conv", "other")):
            with self.subTest(layers=layers), self.assertRaisesRegex(ValueError, "subset"):
                self.challenge(selected_layers=layers)
        for samples in ((), (0, 0), (-1,), (3,), (True,), (0.0,)):
            with self.subTest(samples=samples), self.assertRaisesRegex(ValueError, "sample IDs"):
                self.challenge(selected_samples=samples)

    def test_commit_training_rejects_discontinuous_checkpoints(self):
        changed_before = list(self.traces[1].before_params)
        changed_before[0] += 1
        broken = [self.traces[0], replace(self.traces[1], before_params=tuple(changed_before))]
        with self.assertRaisesRegex(ValueError, "continuous trace"):
            commit_training(self.backend, self.private, 4, broken)

    def test_commit_training_rejects_missing_or_invalid_step_indices(self):
        for traces in (
            [],
            [replace(self.traces[0], step_index=1)],
            [replace(self.traces[0], sample_id=3)],
            [replace(self.traces[0], sample_id=-1)],
        ):
            with self.subTest(traces=traces), self.assertRaises(ValueError):
                commit_training(self.backend, self.private, 4, traces)

    def test_public_submissions_are_immutable_and_contain_no_private_witnesses(self):
        with self.assertRaises(FrozenInstanceError):
            self.submission.round_index = 5
        with self.assertRaises(TypeError):
            self.submission.final_params[0] = 0
        with self.assertRaises(TypeError):
            self.submission.checkpoints[0] = "replacement"
        with self.assertRaises(FrozenInstanceError):
            self.private.registration.client_id = 0
        self.assertEqual(set(asdict(self.private.registration)), {"client_id", "commitments"})
        self.assertEqual(set(asdict(self.submission)), {
            "client_id", "round_index", "final_params", "checkpoints", "sample_order",
        })
        statement, _ = self.challenge()
        serialized_public = json.dumps({
            "registration": asdict(self.private.registration),
            "submission": asdict(self.submission), "statement": statement,
        })
        for salt in self.private.data_salts + self.private.checkpoint_salts[1:-1]:
            self.assertNotIn(salt, serialized_public)
        self.assertNotIn('"trace"', serialized_public)
        self.assertNotIn('"input"', serialized_public)

    def test_public_submission_copies_mutable_sequence_inputs(self):
        final_params = list(self.submission.final_params)
        checkpoints = list(self.submission.checkpoints)
        sample_order = list(self.submission.sample_order)
        submission = replace(
            self.submission, final_params=final_params,
            checkpoints=checkpoints, sample_order=sample_order,
        )
        final_params[0] += 1
        checkpoints[0] = "TEST-ONLY:mutated-after-submission"
        sample_order[0] = (sample_order[0] + 1) % 3
        self.assertEqual(submission.final_params, self.submission.final_params)
        self.assertEqual(submission.checkpoints, self.submission.checkpoints)
        self.assertEqual(submission.sample_order, self.submission.sample_order)

    def test_registration_rejects_float_boolean_or_nonbinary_labels(self):
        for labels in (
            np.array([0.0, 1.0, 0.0]),
            np.array([False, True, False]),
            np.array([0, 2, 0]),
            np.array([0, -1, 0]),
            np.array(["0", "1", "0"]),
        ):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                register_dataset(self.backend, 2, self.images, labels)

    def test_registration_rejects_float_images_wrong_shapes_and_out_of_range_pixels(self):
        too_large = self.images.copy()
        too_large[0, 0, 0] = VALUE_BOUND
        for images in (
            self.images.astype(np.float64),
            self.images.astype(bool),
            np.zeros((3, 15), dtype=np.int64),
            too_large,
        ):
            with self.subTest(shape=images.shape, dtype=images.dtype), self.assertRaises(ValueError):
                register_dataset(self.backend, 2, images, self.labels)
        with self.assertRaises(ValueError):
            register_dataset(self.backend, 2, self.images[:2], self.labels)
        with self.assertRaises(ValueError):
            register_dataset(self.backend, 2, self.images[:0], self.labels[:0])

    def test_private_openings_match_frozen_public_commitments(self):
        statement, indices = self.challenge()
        witnesses = self.private.proof_witnesses(indices)
        self.assertEqual(len(witnesses), len(statement["queue"]))
        for witness, item in zip(witnesses, statement["queue"]):
            trace = witness["trace"]
            commitments = self.backend.commit_batch([
                {"domain": "data", "salt": witness["data_salt"],
                 "values": [trace["sample_id"]] + trace["input"] + [trace["label"]]},
                {"domain": "checkpoint", "salt": witness["before_salt"],
                 "values": [trace["step_index"]] + trace["before_params"]},
                {"domain": "checkpoint", "salt": witness["after_salt"],
                 "values": [trace["step_index"] + 1] + trace["after_params"]},
            ])
            self.assertEqual(commitments, (item["data_commit"], item["before_commit"], item["after_commit"]))
        witnesses[0]["trace"]["input"][0] += 1
        self.assertNotEqual(witnesses[0]["trace"]["input"][0], self.private.traces[indices[0]].input[0])

    def test_nonce_and_registered_dataset_are_part_of_the_server_context(self):
        original, indices = self.challenge()
        replay_challenge, replay_indices = self.challenge(nonce="another-round-challenge")
        self.assertEqual(indices, replay_indices)
        self.assertNotEqual(original["context"], replay_challenge["context"])
        changed_registration = replace(
            self.private.registration, commitments=("TEST-ONLY:another-dataset",) + self.private.registration.commitments[1:],
        )
        substituted, _ = self.challenge(registration=changed_registration)
        self.assertNotEqual(original["context"], substituted["context"])


if __name__ == "__main__":
    unittest.main()
