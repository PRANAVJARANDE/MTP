"""Run sequential paired, all-honest comparisons with inherited console logs."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from src.experiments.artifacts import write_json
from src.experiments.non_iid_comparison import DEFAULTS, progress, read_config


ROOT = Path(__file__).resolve().parent


def normalized_job(job):
    return dict(job, config=dict(DEFAULTS, **job["config"]))


def study_jobs(path):
    study = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if set(study) != {"base_config", "seeds", "dirichlet_alphas", "output_dir"}:
        raise ValueError("study needs base_config, seeds, dirichlet_alphas and output_dir")
    seeds, alphas = study["seeds"], study["dirichlet_alphas"]
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("study seeds must be distinct nonnegative integers")
    if not isinstance(alphas, list) or not alphas or any(isinstance(a, bool) or not isinstance(a, (int, float)) or not math.isfinite(a) or a <= 0 for a in alphas) or len(set(alphas)) != len(alphas):
        raise ValueError("study alphas must be distinct positive finite numbers")
    base = read_config(ROOT / study["base_config"])
    if base["evaluation_interval"] != 1:
        raise ValueError("the rigorous study requires validation accuracy every round")
    output = (ROOT / study["output_dir"]).resolve()
    jobs = []
    for alpha in alphas:
        for seed in seeds:
            name = f"alpha{alpha:g}_seed{seed}"
            cfg = dict(base, seed=seed, dirichlet_alpha=alpha, initial_model_path=None,
                       output_dir=str(output / name))
            jobs.append(dict(name=name, config_path=str(output / "configs" / f"{name}.json"), config=cfg))
    return output, jobs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/non_iid_study.json")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--list-runs", action="store_true", help="validate and display the plan without starting training")
    args = parser.parse_args(argv)
    output, jobs = study_jobs(ROOT / args.config)
    progress(f"Study: {len(jobs)} paired comparisons / {2 * len(jobs)} training runs; sequential execution, 8 honest clients")
    for job in jobs:
        progress(f"{job['name']}: {job['config']['num_rounds']} rounds per condition, validation every round, output={job['config']['output_dir']}")
    if args.list_runs:
        return 0
    plan_path = output / "plan.json"
    if plan_path.exists():
        if [normalized_job(j) for j in json.loads(plan_path.read_text())] != jobs:
            raise ValueError("the saved study plan differs; choose a new study output directory")
        if not args.resume:
            raise ValueError("the study already exists; pass --resume")
    write_json(plan_path, jobs)
    finished = []
    try:
        for index, job in enumerate(jobs, 1):
            config_path = Path(job["config_path"])
            if config_path.exists() and dict(DEFAULTS, **json.loads(config_path.read_text())) != job["config"]:
                raise ValueError("saved job configuration differs: " + str(config_path))
            write_json(config_path, job["config"])
            command = [sys.executable, "-u", str(ROOT / "run_non_iid_comparison.py"), "--config", str(config_path)]
            if args.resume:
                command.append("--resume")
            write_json(output / "status.json", dict(state="running", current=job["name"], index=index,
                       total=len(jobs), finished=finished))
            progress(f"Starting pair {index}/{len(jobs)}: {job['name']}")
            # Inherit stdout/stderr: Python progress and native proof logs remain visible.
            result = subprocess.call(command, cwd=ROOT)
            if result:
                write_json(output / "status.json", dict(state="failed", current=job["name"], exit_code=result, finished=finished))
                return result
            finished.append(job["name"])
    except KeyboardInterrupt:
        write_json(output / "status.json", dict(state="interrupted", current=job["name"], finished=finished))
        progress("Study interrupted. Run the same command with -Resume to continue saved rounds.")
        return 130
    write_json(output / "status.json", dict(state="completed", finished=finished, total=len(jobs)))
    progress("All paired comparisons finished. Each pair contains its measured Excel workbook and per-round CSVs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
