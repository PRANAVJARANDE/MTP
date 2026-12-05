"""Measured paired results and an Excel comparison using the bundled runtime."""

import json
import os
from pathlib import Path
import shutil
import stat
import subprocess

from src.experiments.artifacts import write_json


ROOT = Path(__file__).resolve().parents[2]


def collect_comparison(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    states = {}
    for condition in manifest["conditions"]:
        checkpoint = root / condition / "checkpoint.json"
        state = json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(completed_rounds=0, rounds=[], clients=[], proofs=[])
        final_test = root / condition / "test_final.json"
        state["test"] = json.loads(final_test.read_text()) if final_test.exists() else None
        states[condition] = state
    common = min(s["completed_rounds"] for s in states.values())
    status_file = root / "status.json"
    run_status = json.loads(status_file.read_text(encoding="utf-8-sig")) if status_file.exists() else {}
    return dict(manifest=manifest, states=states, common_rounds=common,
                run_status=run_status,
                complete=all(s["completed_rounds"] == manifest["config"]["num_rounds"] for s in states.values()),
                source_directory=str(root.resolve()))


def ensure_runtime_link(workspace, modules):
    """Refresh only the package link after a bundled runtime update."""
    workspace, modules = Path(workspace), Path(modules)
    workspace.mkdir(parents=True, exist_ok=True)
    junction = workspace / "node_modules"
    # Runtime packages change when Codex updates. A dangling junction exists
    # on disk even though Path.exists() returns False, so replace the link
    # itself rather than trying to create a second one at the same path.
    if os.path.lexists(junction) and junction.resolve() != modules.resolve():
        attributes = os.lstat(junction).st_file_attributes if os.name == "nt" else 0
        if junction.is_symlink():
            junction.unlink()
        elif os.name == "nt" and attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            os.rmdir(junction)  # Removes only the junction, never its target.
        else:
            raise RuntimeError("Expected a runtime link, refusing to replace directory: " + str(junction))
    if not junction.exists():
        command = "$ErrorActionPreference = 'Stop'; New-Item -ItemType Junction -Path '" + str(junction).replace("'", "''") + "' -Target '" + str(modules).replace("'", "''") + "' | Out-Null"
        subprocess.run(["powershell", "-NoProfile", "-Command", command], check=True)


def export_comparison(root, *, render=False):
    root = Path(root).resolve()
    payload = root / "report_data.json"
    write_json(payload, collect_comparison(root))
    runtime = Path(os.environ.get("CODEX_PRIMARY_RUNTIME", Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies"))
    node = runtime / "node/bin/node.exe"
    modules = runtime / "node/node_modules"
    if not node.is_file() or not modules.is_dir():
        raise RuntimeError("Set CODEX_PRIMARY_RUNTIME to the bundled dependency directory returned by load_workspace_dependencies")
    workspace = ROOT / ".tools/non_iid_report_runtime"
    ensure_runtime_link(workspace, modules)
    builder = workspace / "build_non_iid_report.mjs"
    shutil.copyfile(ROOT / "scripts/build_non_iid_report.mjs", builder)
    target = root / "non_iid_comparison.xlsx"
    command = [str(node), str(builder), str(payload), str(target)]
    if render:
        command.append("--render")
    subprocess.run(command, cwd=workspace, check=True)
    return target
