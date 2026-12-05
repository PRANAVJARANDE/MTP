import unittest
import tempfile
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from src.models.vgg11_fixedpoint import *
from src.experiments.vgg11_zk_runner import backtrack, read_config, audit_sample_budget, VGGExperiment, DEFAULTS
from src.proofs.cifar_nova import _valid_expected


class VGG11Tests(unittest.TestCase):
    def test_depth_dimensions_and_parameter_partition(self):
        self.assertEqual((sum(s[5] for s in SPECS),sum(not s[5] for s in SPECS)),(8,3))
        self.assertEqual(PARAMETER_COUNT,1166)
        self.assertEqual([i for indices in LAYER_INDICES.values() for i in indices],list(range(1166)))
        m=CifarCompactVGG11();y,caches=forward(m.get_flat_params(),np.ones(3072,dtype=np.int64)*SCALE)
        self.assertEqual(y.shape,(10,))
        self.assertEqual([c[2].shape[-1] for c in caches[:8]],[32,16,8,8,4,4,2,2])

    def test_preprocessing_keeps_all_rgb32_pixels(self):
        x=np.zeros((1,3,32,32),dtype=np.uint8);x[0,2,31,31]=255
        values=CifarCompactVGG11.preprocess(x)
        self.assertEqual(values.shape,(1,3072));self.assertEqual(values[0,-1],SCALE)
        self.assertEqual(values[0,0],-SCALE)

    def test_private_trace_updates_and_gradient_clipping(self):
        m=CifarCompactVGG11();before=m.get_flat_params()
        x=np.random.default_rng(3).integers(-SCALE,SCALE,3072,dtype=np.int64)
        t=m.train_step(x,3,sample_id=2,step_index=5)
        g,_=gradients(before,x,3)
        expected=np.asarray(before)-np.sign(g)*((np.abs(g)+64)//128)
        np.testing.assert_array_equal(expected,t.after_params)
        self.assertLessEqual(np.max(np.abs(g)),SCALE)
        self.assertTrue(all(np.any(expected[list(ids)]!=np.asarray(before)[list(ids)]) for ids in LAYER_INDICES.values()))
        self.assertEqual(t,VGGStepTrace.from_dict(t.to_dict()))
        self.assertGreater(t.loss,0)

    def test_invalid_integer_inputs_and_bounds_fail_closed(self):
        for value in ([0]*1165,[0.]*1166,[VALUE_BOUND]*1166):
            with self.assertRaises(ValueError):CifarCompactVGG11(params=value)
        with self.assertRaises(ValueError):CifarCompactVGG11().train_step([0]*3072,10)

    def test_vgg_statement_needs_exactly_eleven_boolean_masks(self):
        statement=dict(context='7',masks=[True]*11,queue=[{}])
        self.assertTrue(_valid_expected(statement))
        for masks in ([True]*3, [1]*11, [False]*11):
            with self.subTest(masks=masks):
                self.assertFalse(_valid_expected(dict(statement, masks=masks)))

    def test_backtracking_uses_validation_and_can_keep_model(self):
        initial=CifarCompactVGG11().get_flat_params();candidate=np.asarray(initial)+1
        x=np.zeros((10,3072),dtype=np.int64);y=np.arange(10)
        with patch.object(CifarCompactVGG11,'evaluate',side_effect=[(.4,.2),(.5,.3),(.4,.1),(.41,.2),(.4,.2)]):
            model,attempts=backtrack(initial,candidate,x,y)
        self.assertEqual(model.get_flat_params(),initial)
        self.assertFalse(any(a['accepted'] for a in attempts))

    def test_config_has_only_single_zk_mode(self):
        c=read_config('configs/vgg11_zk_40.json')
        self.assertEqual(c['num_rounds'],40)
        self.assertTrue(c['require_learning_gate'])
        self.assertNotIn('run_mode',c)

    def test_sample_budget_formula_is_not_silently_capped(self):
        self.assertEqual(audit_sample_budget(.5,.25,2),2)
        with self.assertRaises(ValueError):audit_sample_budget(.1,.01,8)

    def test_learning_only_checkpoint_resume_and_status_never_claim_proofs(self):
        data=SimpleNamespace(x_train=np.random.default_rng(7).integers(0,254,(60,3,32,32),dtype=np.uint8),
            y_train=np.tile(np.arange(10),6),x_test=np.full((10,3,32,32),255,dtype=np.uint8),y_test=np.arange(10),
            train_indices=np.arange(60),test_indices=np.arange(10),class_names=tuple(map(str,range(10))),
            source_url='test-only-fixture',archive_md5='test-only-fixture')
        temporary_root=Path(__file__).resolve().parents[1]/'.tools'/'test-vgg'
        temporary_root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
            cfg=dict(DEFAULTS,train_samples=60,validation_samples=20,test_samples=10,num_clients=2,num_rounds=1,
                     output_dir=directory,export_excel=False,require_learning_gate=False)
            experiment=VGGExperiment(cfg,None,data,learning_only=True)
            metrics=experiment.run()
            self.assertEqual(metrics[-1]['round'],1)
            self.assertTrue(all(row['test_accuracy'] is None and row['proof_count']==0 for row in metrics))
            state=json.loads((Path(directory)/'status.json').read_text())
            self.assertEqual(state['phase'],'round_completed')
            cfg=dict(cfg,num_rounds=2)
            resumed=VGGExperiment(cfg,None,data,resume=True,learning_only=True)
            self.assertEqual(resumed.completed,1)
            resumed.run()
            self.assertEqual(resumed.completed,2)
            with self.assertRaises(ValueError):VGGExperiment(dict(cfg,dirichlet_alpha=2),None,data,resume=True,learning_only=True)

if __name__=='__main__':unittest.main()
