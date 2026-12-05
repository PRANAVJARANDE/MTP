"""Joint statements retain both independent audit queues and trusted profiles."""

from copy import deepcopy
import unittest
from run_non_iid_study import normalized_job
from src.experiments.non_iid_comparison import read_config
from src.models.classifier_calibration import COMPACT_CALIBRATION_PROFILE

from src.models.classifier_calibration import CALIBRATION_PROFILE
from src.models.vgg11_fixedpoint import PROFILE
from src.proofs.joint_nova import JointNovaBackend, joint_statement


class JointStatementTests(unittest.TestCase):
    def setUp(self):
        queue = [dict(sample_id=i, step_index=i, data_commit="0", before_commit="0", after_commit="0") for i in range(2)]
        self.image = dict(context="1", masks=[False]*10+[True], queue=queue, circuit_profile=PROFILE)
        self.head = dict(context="2", masks=[False]*10+[True], queue=deepcopy(queue), circuit_profile=CALIBRATION_PROFILE)

    def test_both_full_stage_statements_are_retained(self):
        expected = joint_statement(self.image, self.head)
        self.assertEqual(expected["image"], self.image)
        self.assertEqual(expected["calibration"], self.head)

    def test_missing_head_steps_or_wrong_profiles_rejected(self):
        changed = deepcopy(self.head)
        changed["queue"].pop()
        with self.assertRaises(ValueError): joint_statement(self.image, changed)
        changed = deepcopy(self.head)
        changed["circuit_profile"] = PROFILE
        with self.assertRaises(ValueError): joint_statement(self.image, changed)

    def test_calibration_cannot_drop_classifier_verification(self):
        changed = deepcopy(self.head)
        changed["masks"] = [True] + [False]*10
        with self.assertRaises(ValueError): joint_statement(self.image, changed)

    def test_single_stage_api_cannot_be_used_as_a_joint_proof(self):
        backend = JointNovaBackend.__new__(JointNovaBackend)
        with self.assertRaises(ValueError): backend.prove(self.image, [])
        with self.assertRaises(ValueError): backend.check(self.image, [])
        self.assertFalse(backend.verify(self.image, {}))

    def test_legacy_study_plan_keeps_original_calibration_profile(self):
        old = normalized_job(dict(name="old", config={"seed":7}))
        self.assertEqual(old["config"]["calibration_proof_profile"], CALIBRATION_PROFILE)
        new = normalized_job(dict(name="old", config={"seed":7,"calibration_proof_profile":"cifar10-vgg11-calibration-compact-q65536-v1"}))
        self.assertNotEqual(old,new)

    def test_compact_main_config_requires_explicit_profile_choice(self):
        self.assertEqual(read_config("configs/non_iid_compact_proofs.json")["calibration_proof_profile"], COMPACT_CALIBRATION_PROFILE)
        self.assertEqual(read_config("configs/non_iid_per_round.json")["calibration_proof_profile"], CALIBRATION_PROFILE)


if __name__ == "__main__": unittest.main()
