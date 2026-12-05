import unittest
import numpy as np
from src.proofs.cifar_nova import CifarNovaBackend,ROOT
from src.proofs.committed_training import register_native,train_native
from src.models.vgg11_fixedpoint import PROFILE,SCALE
from src.models.classifier_calibration import CALIBRATION_PROFILE

class BoundedMnistTests(unittest.TestCase):
    def test_300_extreme_steps_remain_bounded_and_record_clipping(self):
        for name,profile in [('image',PROFILE),('calibration',CALIBRATION_PROFILE)]:
            with self.subTest(name=name), CifarNovaBackend(
                ROOT/f'native/zkvfl-prover/target/release/mnist-bounded-{name}.exe',
                profile=profile,learning_only=True,bounded_learning=True) as backend:
                image=np.full((1,3072),SCALE,dtype=np.int64)
                if name=='calibration': image[:,:16]=64*SCALE;image[:,16:]=0
                private=register_native(backend,0,image,np.array([0]))
                result,response=train_native(backend,private,[8*SCALE]*1166,[0]*300,1,prototypes=name=='image')
                self.assertLessEqual(max(abs(v) for v in result.final_params),8*SCALE)
                self.assertFalse(backend.verify({},None))
                self.assertIn('disabled',backend._call({'op':'prove'})['error'])
                if name=='image':
                    self.assertGreater(response['range_stats']['activation_clips'],0)
                    self.assertGreater(max(response['range_stats']['layer_peak_fixed']),1<<24)
                    self.assertLess(max(response['range_stats']['layer_peak_fixed']),1<<32)
