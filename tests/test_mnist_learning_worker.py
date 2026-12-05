from pathlib import Path
import unittest

import numpy as np

from src.models.classifier_calibration import CALIBRATION_PROFILE
from src.models.vgg11_fixedpoint import PROFILE, SCALE
from src.proofs.cifar_nova import CifarNovaBackend, ROOT
from src.proofs.committed_training import register_native, train_native
from src.proofs.nova import ProofGenerationError, ProverUnavailable


@unittest.skipUnless((ROOT / 'native/zkvfl-prover/target/release/mnist-learning-image.exe').exists(), 'Build the MNIST learning workers')
class MnistLearningWorkerTests(unittest.TestCase):
    def test_learning_rate_and_proof_operations_are_explicit(self):
        for name, profile in [('mnist-learning-image', PROFILE), ('mnist-learning-calibration', CALIBRATION_PROFILE),
                              ('mnist-learning-image-lr8192',PROFILE),('mnist-learning-calibration-lr8192',CALIBRATION_PROFILE)]:
            denominator = 8192 if name.endswith('lr8192') else 1024
            binary = ROOT / 'native/zkvfl-prover/target/release' / (name + '.exe')
            with self.subTest(name=name):
                with self.assertRaises(ProverUnavailable):
                    CifarNovaBackend(binary, profile=profile)
                with CifarNovaBackend(binary, profile=profile, learning_only=True, learning_denominator=denominator) as backend:
                    private = register_native(backend, 0, np.zeros((1,3072),dtype=np.int64), np.array([0]))
                    submission, _ = train_native(backend, private, [0]*1166, [0], 1)
                    self.assertEqual(submission.final_params[1156], SCALE // denominator)
                    self.assertEqual(sum(abs(x) for x in submission.final_params), SCALE // denominator)
                    with self.assertRaises(ProofGenerationError):
                        backend.prove({}, [])
                    self.assertFalse(backend.verify({}, None))
                    self.assertIn('disabled', backend._call({'op':'prove'})['error'])
