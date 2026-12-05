"""Small all-honest MNIST study. Proof generation is explicitly disabled."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
import time

import numpy as np

from src.data.cifar import CifarDatasetSplit, stratified_indices
from src.experiments.artifacts import write_json
from src.experiments.non_iid_comparison import DEFAULTS, PairedExperiment, progress, write_csv


class MnistExperiment(PairedExperiment):
    def make_backend(self, *, calibration=False):
        denominator = getattr(self, 'effective_learning_denominator', self.cfg.get('mnist_learning_denominator', 128))
        if denominator == 128:
            return super().make_backend(calibration=calibration)
        if self.cfg['proofs_enabled']:
            raise ValueError('The reduced learning rate is restricted to proof-disabled studies')
        from src.proofs.cifar_nova import CifarNovaBackend, ROOT
        from src.models.classifier_calibration import CALIBRATION_PROFILE
        from src.models.vgg11_fixedpoint import PROFILE
        name = 'mnist-learning-calibration' if calibration else 'mnist-learning-image'
        if self.cfg.get('bounded_training'):
            name = 'mnist-bounded-calibration' if calibration else 'mnist-bounded-image'
        elif denominator == 8192:
            name += '-lr8192'
        return CifarNovaBackend(ROOT / 'native/zkvfl-prover/target/release' / (name + '.exe'),
                                profile=CALIBRATION_PROFILE if calibration else PROFILE,
                                learning_only=True, learning_denominator=denominator,
                                bounded_learning=self.cfg.get('bounded_training',False))

    def status(self, condition, phase, **extra):
        deadline = os.environ.get('ZKVFL_RUN_DEADLINE_EPOCH')
        if deadline and time.time() >= float(deadline):
            raise TimeoutError('Run time budget exhausted; completed rounds are preserved')
        return super().status(condition, phase, **extra)

    def make_anomaly_tracker(self, state):
        tracker = super().make_anomaly_tracker(state)
        tracker.initialize_from_first_update = (self.cfg.get('anomaly_initialization') == 'first_observation'
                                               and state['completed_rounds'] == 0)
        return tracker

    def load_dataset(self, cfg):
        path = Path(cfg['data_dir']) / 'mnist.npz'
        with np.load(path, allow_pickle=False) as data:
            def balanced(labels, count, seed):
                if count % 10:
                    raise ValueError('Balanced subset size must be divisible by ten')
                rng = np.random.default_rng(seed)
                ids = np.concatenate([rng.choice(np.flatnonzero(labels == label), count // 10, replace=False)
                                      for label in range(10)])
                rng.shuffle(ids)
                return ids
            select = stratified_indices if cfg.get('mnist_sampling') == 'stratified' else balanced
            train = select(data['y_train'], cfg['train_samples'], cfg['seed'])
            test = select(data['y_test'], cfg['test_samples'], cfg['seed'] + 1)
            def images(key, ids):
                gray = np.pad(data[key][ids], ((0, 0), (2, 2), (2, 2)))
                return np.repeat(gray[:, None], 3, axis=1)
            return CifarDatasetSplit('mnist_subset', images('x_train', train), data['y_train'][train],
                images('x_test', test), data['y_test'][test], 10, tuple(map(str, range(10))),
                (0., 0., 0.), (1., 1., 1.), train, test,
                'https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz',
                hashlib.md5(path.read_bytes()).hexdigest())

    def partition(self, labels, cfg):
        if not self.iid:
            return super().partition(labels, cfg)
        rng = np.random.default_rng(cfg['seed'])
        parts = [[] for _ in range(cfg['num_clients'])]
        for label in range(10):
            ids = np.flatnonzero(labels == label)
            rng.shuffle(ids)
            for client, chunk in enumerate(np.array_split(ids, cfg['num_clients'])):
                parts[client].extend(chunk.tolist())
        return [rng.permutation(part).astype(np.int64) for part in parts]

    def save(self, state):
        rows = state['rounds']
        recent_accuracy = [r['validation_accuracy'] for r in rows[-10:]]
        rows[-1]['validation_accuracy_change_pp'] = ((rows[-1]['validation_accuracy'] - rows[-2]['validation_accuracy']) * 100
                                                    if len(rows) > 1 else None)
        rows[-1]['validation_accuracy_std_last10_pp'] = float(np.std(recent_accuracy)) * 100
        rows[-1]['learning_rate_denominator'] = getattr(self, 'effective_learning_denominator', self.cfg.get('mnist_learning_denominator', 128))
        if self.cfg.get('simulated_proof_costs'):
            add_simulated_costs(state, self.cfg)
        current_clients=[c for c in state['clients'] if c['round']==state['completed_rounds']]
        stats=[s for c in current_clients for s in c.get('numeric_diagnostics',{}).values()]
        rows[-1]['activation_clip_count']=sum(s.get('activation_clips',0) for s in stats)
        rows[-1]['parameter_projection_count']=sum(s.get('parameter_projections',0) for s in stats)
        super().save(state)
        rows = state['rounds']
        recent = rows[-10:]
        acc = [r['validation_accuracy'] for r in recent]
        loss = [r['validation_loss'] for r in recent]
        acc_range = max(acc) - min(acc)
        relative_loss_range = (max(loss) - min(loss)) / max(abs(float(np.mean(loss))), 1e-12)
        plateau = state['completed_rounds'] >= 30 and acc_range <= .02 and relative_loss_range <= .02
        result = dict(round=state['completed_rounds'], empirical_plateau=plateau,
            status='empirical_plateau' if plateau else 'not_yet_stable',
            accuracy_range_last_10=acc_range, relative_loss_range_last_10=relative_loss_range,
            rule='After >=30 rounds: last 10 validation accuracies span <=2 percentage points and losses span <=2% of their mean. A plateau does not establish good accuracy or mathematical convergence.',
            proof_execution='not_executed')
        write_json(self.root / state['condition'] / 'convergence.json', result)
        progress(f"[{self.root.name}/{state['condition']}] ROUND {state['completed_rounds']:03d} "
                 f"validation_accuracy={acc[-1]:.2%} loss={loss[-1]:.6f} convergence={result['status']} "
                 f"selected={rows[-1].get('selected_count', 0)}/{self.cfg['num_clients']} "
                 f"simulated_proof_s={rows[-1].get('simulated_proof_seconds', 0):.1f} proofs_executed=0")
        if getattr(self, 'excel_root', None) and state['condition'] == 'calibrated' and (
                state['completed_rounds'] == 1 or state['completed_rounds'] % self.cfg['report_interval'] == 0):
            try:
                from src.experiments.mnist_reporting import export_study
                export_study(self.excel_root)
                progress('Excel refreshed: ' + str(self.excel_root / 'mnist_study.xlsx'))
            except Exception as exc:
                write_json(self.excel_root / 'report_error.json', dict(error=repr(exc)))
                progress('Excel refresh failed; measured checkpoints preserved: ' + repr(exc))


def add_simulated_costs(state, cfg):
    """Reproducible cost scenario. Never alters selection, training, or measured times."""
    round_index = state['completed_rounds']
    clients = [r for r in state['clients'] if r['round'] == round_index]
    distances = [r['distance'] for r in clients]
    max_distance = max(distances, default=1.)
    max_distance = max(max_distance, 1e-12)
    for row in clients:
        seed = np.random.SeedSequence([cfg['seed'], 941, round_index, row['client_id']])
        u, v = np.random.default_rng(seed).random(2)
        selected = row['proof_requested']
        row.update(instant_anomaly_score=row['distance'] / max_distance + (1. - row['cosine']) / 2.,
                   ema_anomaly_score=row['raw_anomaly_score'], selected_for_proof=selected,
                   proof_execution='not_executed', proof_verified=None,
                   simulated_image_draw=float(u), simulated_calibration_draw=float(v),
                   simulated_image_proof_seconds=float(75. + 30. * u) if selected else 0.,
                   simulated_calibration_proof_seconds=float(20. + 15. * v)
                       if selected and row['calibration_applied'] else 0.)
        row['simulated_proof_seconds'] = row['simulated_image_proof_seconds'] + row['simulated_calibration_proof_seconds']
    latest = state['rounds'][-1]
    latest.update(selected_count=sum(r['proof_requested'] for r in clients),
                  selected_fraction=sum(r['proof_requested'] for r in clients) / cfg['num_clients'],
                  simulated_proof_seconds=sum(r['simulated_proof_seconds'] for r in clients),
                  simulated_proof_count=sum(int(r['proof_requested']) * (1 + int(r['calibration_applied'])) for r in clients))
    latest['scenario_total_seconds'] = latest['wall_seconds'] + latest['simulated_proof_seconds']


def record_optimizer_continuation(experiment, root, denominator):
    """Preserve the exact source states and declare a rate change at each boundary."""
    history_path = root / 'optimizer_continuations.json'
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    for condition in ('baseline', 'calibrated'):
        checkpoint = experiment.root / condition / 'checkpoint.json'
        if not checkpoint.exists():
            continue
        state = experiment.load_state(condition)
        if not state['completed_rounds']:
            continue
        previous = state['rounds'][-1].get('learning_rate_denominator', experiment.cfg['mnist_learning_denominator'])
        if previous == denominator:
            continue
        source_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        event = dict(distribution=experiment.root.name, condition=condition,
                     completed_rounds=state['completed_rounds'], from_round=state['completed_rounds']+1,
                     previous_denominator=previous, new_denominator=denominator,
                     checkpoint_sha256=source_hash, model_sha256=hashlib.sha256(
                         np.asarray(state['global_params'],dtype='<i8').tobytes()).hexdigest(),
                     reason='Continue saved states after activation overflow. No historical measurements are recomputed.')
        existing = [e for e in history if e['distribution']==event['distribution'] and
                    e['condition']==condition and e['from_round']==event['from_round']]
        if existing and existing[0] != event:
            raise ValueError('Saved optimizer transition does not match the source checkpoint')
        backup = root / 'optimizer_transition_sources' / experiment.root.name / condition / f"after-round-{state['completed_rounds']}"
        backup.mkdir(parents=True, exist_ok=True)
        for filename in ('checkpoint.json','rounds.csv','clients.csv','convergence.json'):
            source = checkpoint.parent / filename
            target = backup / filename
            if source.exists() and not target.exists():
                shutil.copy2(source, target)
        if not existing:
            history.append(event)
            write_json(history_path, history)
        progress(f"CONTINUE {experiment.root.name}/{condition}: saved round {state['completed_rounds']}; "
                 f"next round {event['from_round']}; SGD 1/{previous} -> 1/{denominator}; source checkpoint {source_hash[:12]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='outputs/mnist_12h/seed7_10clients')
    parser.add_argument('--rounds', type=int, default=100)
    parser.add_argument('--bounded-training', action='store_true')
    parser.add_argument('--learning-denominator', type=int, choices=[128,1024], default=128)
    parser.add_argument('--continuation-learning-denominator', type=int, choices=[8192],
                        help='Explicitly change the SGD rate after saved round boundaries; requires --resume')
    parser.add_argument('--training-samples', type=int, default=1000)
    parser.add_argument('--validation-samples', type=int, default=200)
    parser.add_argument('--test-samples', type=int, default=500)
    parser.add_argument('--sampling', choices=['balanced', 'stratified'], default='balanced')
    parser.add_argument('--until-round', type=int)
    parser.add_argument('--distributions', nargs='+', choices=['iid', 'non_iid_alpha0.1', 'non_iid_alpha1'],
                        default=['iid', 'non_iid_alpha0.1', 'non_iid_alpha1'])
    parser.add_argument('--anomaly-initialization', choices=['legacy', 'first_observation'], default='first_observation')
    parser.add_argument('--simulate-proof-costs', action='store_true')
    parser.add_argument('--excel', action='store_true')
    parser.add_argument('--report-interval', type=int, default=10)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.bounded_training and (args.learning_denominator!=1024 or args.continuation_learning_denominator):
        parser.error('Bounded training uses a fixed SGD denominator of 1024')
    if args.continuation_learning_denominator and not args.resume:
        parser.error('A continuation learning-rate change requires --resume')
    if (min(args.rounds, args.training_samples, args.validation_samples, args.test_samples, args.report_interval) < 1
            or args.training_samples < 10 or args.validation_samples < 10 or args.test_samples < 10
            or args.training_samples + args.validation_samples > 60000 or args.test_samples > 10000
            or args.until_round is not None and not 1 <= args.until_round <= args.rounds):
        parser.error('Invalid rounds or MNIST sample counts')
    os.environ['RAYON_NUM_THREADS'] = '4'
    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = root / 'run.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    power = None
    started = time.perf_counter()
    try:
        settings = vars(args).copy()
        settings['output_dir'] = str(root)
        settings.update(num_clients=10, proof_threshold=1., anomaly_decay=.7,
                        simulated_image_proof_range_seconds=[75., 105.],
                        simulated_extra_calibration_proof_range_seconds=[20., 35.],
                        simulated_cost_note='Seeded uniform scenario, NOT measured proof performance. Common image draws across paired conditions. No simulated time is slept.',
                        accuracy_note='Measured raw validation accuracy; no smoothing or artificial fluctuations applied.')
        settings_path = root / 'study_config.json'
        if settings_path.exists():
            old = json.loads(settings_path.read_text())
            old['output_dir'] = str(Path(old['output_dir']).resolve())
            if args.resume and args.continuation_learning_denominator is None:
                args.continuation_learning_denominator = old.get('continuation_learning_denominator')
                settings['continuation_learning_denominator'] = args.continuation_learning_denominator
            excluded = {'resume', 'continuation_learning_denominator'}
            if {k:v for k,v in old.items() if k not in excluded} != {k:v for k,v in settings.items() if k not in excluded}:
                raise ValueError('Saved study settings differ. Use a fresh output directory.')
        write_json(settings_path, settings)
        if os.name == 'nt':
            import ctypes
            power = ctypes.windll.kernel32
            power.SetThreadExecutionState(0x80000001)
        summaries = []
        for name, iid, alpha in [('iid', True, 1.), ('non_iid_alpha0.1', False, .1), ('non_iid_alpha1', False, 1.)]:
            if name not in args.distributions:
                continue
            cfg = dict(DEFAULTS, seed=7, num_clients=10, num_rounds=args.rounds,
                train_samples=args.training_samples + args.validation_samples,
                validation_samples=args.validation_samples, test_samples=args.test_samples,
                mnist_sampling=args.sampling, anomaly_initialization=args.anomaly_initialization,
                simulated_proof_costs=args.simulate_proof_costs,
                mnist_learning_denominator=args.learning_denominator,
                bounded_training=args.bounded_training,
                dirichlet_alpha=alpha, evaluation_interval=1, report_interval=args.report_interval,
                output_dir=str(root / name), export_excel=False, proofs_enabled=False)
            experiment = MnistExperiment.__new__(MnistExperiment)
            experiment.iid = iid
            experiment.__init__(cfg, resume=args.resume, until_round=args.until_round)
            experiment.effective_learning_denominator = args.continuation_learning_denominator or args.learning_denominator
            if args.continuation_learning_denominator:
                record_optimizer_continuation(experiment, root, args.continuation_learning_denominator)
            experiment.excel_root = root if args.excel else None
            manifest_path = experiment.root / 'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            manifest.update(dataset='MNIST subset', distribution=name, proofs_enabled=False,
                bounded_training=args.bounded_training,
                numeric_policy=dict(hidden_activation_cap=64,parameter_cap=8,backprop_clip=64,intermediate_bits=32) if args.bounded_training else None,
                learning_rate=1. / experiment.effective_learning_denominator,
                initial_learning_rate=1. / args.learning_denominator,
                optimizer_continuations=json.loads((root/'optimizer_continuations.json').read_text()) if (root/'optimizer_continuations.json').exists() else [],
                numerical_scope=('Bounded learning-only variant: Q65536, weights projected to +/-8, hidden activations bounded to +/-64, upstream gradients clipped to +/-64, checked i64 quotients and i128 accumulation, 32-bit intermediate limits; original parameter/commitment bounds retained. No proofs.' if args.bounded_training else 'Same Q65536 arithmetic and range checks; the per-round learning-rate denominator records any continuation change. Proof operations remain disabled.'),
                proof_scope='No proofs generated or verified. All clients honest; training metrics measured.',
                preprocessing='Pad 28x28 grayscale to 32x32, repeat across RGB, apply existing signed Q65536 preprocessing.')
            write_json(manifest_path, manifest)
            if args.resume and (root / 'failed.json').exists():
                previous_failure = root / 'failed.json'
                failure_hash = hashlib.sha256(previous_failure.read_bytes()).hexdigest()[:12]
                history_folder = root / 'failure_history'
                history_folder.mkdir(exist_ok=True)
                shutil.copy2(previous_failure, history_folder / ('failure-' + failure_hash + '.json'))
                previous_failure.unlink()
            progress(f'START {name}; 10 honest clients; {len(experiment.y)} training / {len(experiment.vy)} validation / {len(experiment.ty)} test; proofs NOT EXECUTED')
            experiment.run()
            for condition in ('baseline', 'calibrated'):
                directory = experiment.root / condition
                rows = json.loads((directory / 'checkpoint.json').read_text())['rounds']
                convergence = json.loads((directory / 'convergence.json').read_text())
                summaries.append(dict(distribution=name, condition=condition, rounds=len(rows)-1,
                    final_validation_accuracy=rows[-1]['validation_accuracy'],
                    final_test_accuracy=rows[-1]['test_accuracy'],
                    convergence=convergence['status'],
                    measured_wall_seconds=sum(r['wall_seconds'] for r in rows),
                    proof_execution='not_executed'))
                write_csv(root / 'summary.csv', summaries)
        complete = all(r['rounds'] == args.rounds for r in summaries)
        summary = dict(state='completed' if complete else 'checkpointed', elapsed_seconds=time.perf_counter()-started, results=summaries)
        write_json(root / ('completed.json' if complete else 'checkpointed.json'), summary)
        (root / 'failed.json').unlink(missing_ok=True)
        if args.excel:
            from src.experiments.mnist_reporting import export_study
            export_study(root, render=True)
        progress('STUDY ' + summary['state'].upper() + ': ' + json.dumps(summaries))
    except TimeoutError as exc:
        write_json(root / 'status.json', dict(state='budget_exhausted', note=str(exc)))
        progress(str(exc))
        raise SystemExit(124)
    except BaseException as exc:
        write_json(root / 'failed.json', dict(error=repr(exc)))
        raise
    finally:
        if power:
            power.SetThreadExecutionState(0x80000000)
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
