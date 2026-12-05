"""Replay the exact saved failure using original and reduced SGD steps."""
import json
import argparse
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_mnist_study import MnistExperiment
from src.experiments.artifacts import write_json
from src.proofs.cifar_nova import CifarNovaBackend, ROOT
from src.proofs.committed_training import register_native, train_native
from src.proofs.nova import ProofGenerationError
from src.proofs.vgg11_protocol import training_schedule

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source', default='outputs/mnist_300_12h/seed7_10clients_22000train/iid')
parser.add_argument('--condition', choices=['baseline','calibrated'], default='baseline')
parser.add_argument('--round', type=int, default=13)
parser.add_argument('--client',type=int,default=0)
parser.add_argument('--bounded-second',action='store_true')
parser.add_argument('--denominators', nargs=2, type=int, default=[128,1024])
parser.add_argument('--output', default='outputs/mnist_300_12h/overflow_fix_check.json')
args = parser.parse_args()
source = ROOT / args.source
cfg = json.loads((source / 'manifest.json').read_text())['config']
saved = json.loads((source / args.condition / 'checkpoint.json').read_text())
results = []
with tempfile.TemporaryDirectory(dir=ROOT / '.tools') as directory:
    cfg = dict(cfg, output_dir=directory)
    exp = MnistExperiment.__new__(MnistExperiment)
    exp.iid = True
    exp.__init__(cfg)
    ids = exp.parts[args.client]
    schedule = training_schedule(len(ids), 1, cfg['seed'] + 1000 * args.round + args.client)
    for trial, denominator in enumerate(args.denominators):
        suffix = '-lr8192' if denominator == 8192 else ''
        options = {} if denominator == 128 else dict(
            executable=ROOT / 'native/zkvfl-prover/target/release' / ('mnist-learning-image'+suffix+'.exe'),
            learning_only=True, learning_denominator=denominator)
        if args.bounded_second and trial==1:
            options.update(executable=ROOT/'native/zkvfl-prover/target/release/mnist-bounded-image.exe',bounded_learning=True)
        with CifarNovaBackend(**options) as backend:
            private = register_native(backend, args.client, exp.x[ids], exp.y[ids])
            try:
                submission, response = train_native(backend, private, saved['global_params'], schedule, args.round,
                                                     prototypes=args.condition=='calibrated')
                results.append(dict(denominator=denominator, passed=True, steps=len(schedule),
                                    bounded=bool(args.bounded_second and trial==1),range_stats=response.get('range_stats'),training_seconds=response['training_seconds']))
            except ProofGenerationError as exc:
                results.append(dict(denominator=denominator, passed=False, error=str(exc)))
    if results[0]['passed'] or not results[1]['passed']:
        raise RuntimeError('The expected failure/fix comparison was not reproduced: ' + repr(results))
write_json(ROOT / args.output, dict(
    scope=f'Exact IID {args.condition} round {args.round}, client {args.client}, saved round-{saved["completed_rounds"]} weights and identical image schedule', results=results))
print(json.dumps(results), flush=True)
