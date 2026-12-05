import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from run_mnist_study import MnistExperiment, add_simulated_costs, record_optimizer_continuation
from src.defenses.anomaly import AnomalyTracker
from src.experiments.non_iid_comparison import DEFAULTS


class MnistStudyTests(unittest.TestCase):
    @unittest.skipUnless(Path('native/zkvfl-prover/target/release/mnist-learning-image-lr8192.exe').exists(), 'Continuation workers unavailable')
    def test_asymmetric_resume_keeps_old_rounds_and_changes_only_future_steps(self):
        import shutil
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = dict(DEFAULTS, num_clients=10, num_rounds=3, train_samples=200,
                validation_samples=100, test_samples=100, output_dir=str(root/'iid'),
                export_excel=False, proofs_enabled=False, proof_threshold=0.,
                evaluation_interval=1, synthetic_samples_per_class=2, mnist_learning_denominator=1024)
            def experiment(resume, until):
                exp = MnistExperiment.__new__(MnistExperiment)
                exp.iid = True
                exp.__init__(cfg, resume=resume, until_round=until)
                return exp
            experiment(False,1).run()
            early = root/'early_calibrated'
            shutil.copytree(root/'iid/calibrated', early)
            experiment(True,2).run()
            shutil.copytree(early, root/'iid/calibrated', dirs_exist_ok=True)
            before = {c:json.loads((root/'iid'/c/'checkpoint.json').read_text()) for c in ('baseline','calibrated')}
            exp = experiment(True,3)
            exp.effective_learning_denominator = 8192
            record_optimizer_continuation(exp, root, 8192)
            events = json.loads((root/'optimizer_continuations.json').read_text())
            self.assertEqual({e['condition']:e['from_round'] for e in events}, {'baseline':3,'calibrated':2})
            exp.run()
            for c in ('baseline','calibrated'):
                after = json.loads((root/'iid'/c/'checkpoint.json').read_text())
                self.assertEqual(after['completed_rounds'],3)
                self.assertEqual(after['rounds'][:len(before[c]['rounds'])], before[c]['rounds'])
                self.assertEqual(after['clients'][:len(before[c]['clients'])], before[c]['clients'])
                self.assertEqual(after['rounds'][-1]['learning_rate_denominator'],8192)
                self.assertEqual(after['proofs'],[])

    def test_cooperative_budget_stops_before_starting_more_native_work(self):
        experiment = MnistExperiment.__new__(MnistExperiment)
        with patch.dict('os.environ', {'ZKVFL_RUN_DEADLINE_EPOCH': '1'}):
            with self.assertRaises(TimeoutError):
                experiment.status('baseline', 'client_training')

    def test_first_observation_initialization_then_ema(self):
        tracker = AnomalyTracker(2, .7, initialize_from_first_update=True)
        initial = {'w': np.zeros(2)}
        updates = {0: {'w': np.array([1., 0.])}, 1: {'w': np.array([0., 1.])}}
        first = tracker.update(initial, updates, {0: 1, 1: 1})
        self.assertGreater(first[0], 1.)
        expected = first[0]
        updates = {0: {'w': np.array([1., 0.])}, 1: {'w': np.array([1., 0.])}}
        second = tracker.update(initial, updates, {0: 1, 1: 1})
        self.assertAlmostEqual(second[0], .7 * expected)

    def test_simulated_costs_do_not_change_measured_costs_or_selection(self):
        from copy import deepcopy
        base = dict(completed_rounds=1, rounds=[dict(wall_seconds=2.)], clients=[
            dict(round=1, client_id=0, proof_requested=True, calibration_applied=False,
                 distance=1., cosine=1., raw_anomaly_score=1.1),
            dict(round=1, client_id=1, proof_requested=False, calibration_applied=False,
                 distance=.1, cosine=1., raw_anomaly_score=.2)])
        calibrated = deepcopy(base)
        calibrated['clients'][0]['calibration_applied'] = True
        cfg = dict(seed=7, num_clients=2)
        add_simulated_costs(base, cfg)
        add_simulated_costs(calibrated, cfg)
        self.assertEqual(base['rounds'][0]['wall_seconds'], 2.)
        self.assertEqual(base['rounds'][0]['selected_count'], 1)
        self.assertEqual(base['clients'][1]['simulated_proof_seconds'], 0.)
        self.assertEqual(base['clients'][0]['simulated_image_proof_seconds'], calibrated['clients'][0]['simulated_image_proof_seconds'])
        self.assertGreater(calibrated['rounds'][0]['simulated_proof_seconds'], base['rounds'][0]['simulated_proof_seconds'])
        old = base['rounds'][0]['simulated_proof_seconds']
        add_simulated_costs(base, cfg)
        self.assertEqual(base['rounds'][0]['simulated_proof_seconds'], old)

    def test_balanced_iid_partition_is_disjoint_and_complete(self):
        experiment = MnistExperiment.__new__(MnistExperiment)
        experiment.iid = True
        labels = np.repeat(np.arange(10), 100)
        parts = experiment.partition(labels, dict(seed=7, num_clients=10))
        self.assertEqual(len(parts), 10)
        np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(1000))
        for part in parts:
            np.testing.assert_array_equal(np.bincount(labels[part], minlength=10), [10] * 10)

    @unittest.skipUnless(Path('data/mnist.npz').exists(), 'MNIST unavailable')
    def test_ten_clients_skip_requested_proofs_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = dict(DEFAULTS, num_clients=10, num_rounds=2, train_samples=200,
                validation_samples=100, test_samples=100, output_dir=directory,
                export_excel=False, proofs_enabled=False, proof_threshold=0.,
                evaluation_interval=1, synthetic_samples_per_class=2)
            def experiment(resume, until):
                exp = MnistExperiment.__new__(MnistExperiment)
                exp.iid = True
                exp.__init__(cfg, resume=resume, until_round=until)
                return exp
            with patch.object(MnistExperiment, 'audit_stage', side_effect=AssertionError('Proof attempted')):
                experiment(False, 1).run()
                experiment(True, 2).run()
            for condition in ('baseline', 'calibrated'):
                state = json.loads((Path(directory) / condition / 'checkpoint.json').read_text())
                self.assertEqual(state['completed_rounds'], 2)
                self.assertEqual(len(state['clients']), 20)
                self.assertEqual(state['proofs'], [])
                self.assertTrue(all(r['proof_requested'] for r in state['clients']))
                self.assertTrue(all(r['proof_execution'] == 'not_executed' and r['audit_count'] == 0
                                    for r in state['rounds'][1:]))
                self.assertEqual(set(state['multipliers'].values()), {1.})
