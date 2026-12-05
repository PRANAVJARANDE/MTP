"""Export measured MNIST records and explicitly simulated proof costs."""
import json
import os
from pathlib import Path
import shutil
import subprocess

from src.experiments.artifacts import write_json
from src.experiments.non_iid_reporting import ensure_runtime_link

ROOT = Path(__file__).resolve().parents[2]
SKILL = Path('C:/Users/prana/.codex/plugins/cache/openai-primary-runtime/spreadsheets/26.1204.11421/skills/spreadsheets')


def export_study(root, *, render=False):
    root = Path(root).resolve()
    settings = json.loads((root / 'study_config.json').read_text())
    budget_path = root / 'budget_status.json'
    data = dict(settings=settings, conditions=[], partitions=[],
                run_status=json.loads(budget_path.read_text()) if budget_path.exists() else {})
    for distribution in settings['distributions']:
        folder = root / distribution
        manifest_path = folder / 'manifest.json'
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            data['partitions'].extend(dict(distribution=distribution, **c) for c in manifest['clients'])
        for condition in ('baseline', 'calibrated'):
            path = folder / condition / 'checkpoint.json'
            state = json.loads(path.read_text()) if path.exists() else dict(completed_rounds=0, rounds=[], clients=[])
            test_path = folder / condition / 'test_final.json'
            state['test'] = json.loads(test_path.read_text()) if test_path.exists() else None
            convergence = folder / condition / 'convergence.json'
            state['convergence'] = json.loads(convergence.read_text()) if convergence.exists() else None
            data['conditions'].append(dict(state, distribution=distribution, condition=condition))
    write_json(root / 'report_data.json', data)
    runtime = Path(os.environ['CODEX_PRIMARY_RUNTIME'])
    workspace = ROOT / '.tools/mnist_report_runtime'
    ensure_runtime_link(workspace, runtime / 'node/node_modules')
    builder = workspace / 'build_mnist_report.mjs'
    shutil.copyfile(ROOT / 'scripts/build_mnist_report.mjs', builder)
    command = [str(runtime / 'node/bin/node.exe'), str(builder), str(root / 'report_data.json'), str(root / 'mnist_study.xlsx')]
    if render:
        command.append('--render')
    result = subprocess.run(command, cwd=workspace, capture_output=True, text=True, timeout=180)
    if result.returncode:
        (root / 'report_builder.stderr.log').write_text(result.stderr, encoding='utf-8')
        raise RuntimeError('Excel builder failed: ' + result.stderr[-1800:])
    python = str(runtime / 'python/python.exe')
    target = str(root / 'mnist_study.xlsx')
    roles = ['--print-output', 'Summary', '--print-output', 'Accuracy curves', '--print-input', 'Rounds',
             '--print-input', 'Client rounds', '--print-output', 'Client summary', '--print-input', 'Partitions',
             '--print-input', 'Assumptions', '--print-output', 'Class results']
    # The bundled formatter calls POSIX fchmod, which Windows does not expose.
    # Permission preservation is unnecessary for a new workspace file.
    wrapper = "import os,sys,runpy; setattr(os,'fchmod',getattr(os,'fchmod',lambda fd,mode:None)); script=sys.argv.pop(1); runpy.run_path(script,run_name='__main__')"
    # A second formatter pass stabilizes Print_Titles ordering after Print_Area creation.
    for script, arguments in [('set_default_font.py', ['--middle', *roles]),
                              ('set_default_font.py', ['--middle', *roles]), ('check_formulas.py', [])]:
        result = subprocess.run([python, '-c', wrapper, str(SKILL / 'container_tools' / script), target, *arguments],
                                capture_output=True, text=True, timeout=120)
        if result.returncode:
            raise RuntimeError(script + ': ' + result.stdout[-1500:] + result.stderr[-1500:])
    (root / 'report_error.json').unlink(missing_ok=True)
    return root / 'mnist_study.xlsx'
