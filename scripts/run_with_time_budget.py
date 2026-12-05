"""Foreground process supervisor with a wall-clock budget for its whole tree.

Stop one minute before the requested limit to reserve time for tree cleanup.
An interrupted round is not committed. Earlier atomic checkpoints remain usable.
"""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def stop_tree(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        result = subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                                capture_output=True, text=True, timeout=20)
        if result.returncode and process.poll() is None:
            raise RuntimeError("Could not stop the experiment tree: " + result.stderr)
    else:
        os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=20)


def supervise(command, hours, output):
    if not math.isfinite(hours) or hours <= 0:
        raise ValueError("hours must be positive and finite")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    # Even very short test budgets leave a fraction for cleanup.
    reserve = min(60, hours * 3600 * 0.1)
    work_seconds = hours * 3600 - reserve
    options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    process = subprocess.Popen(command, **options)
    status_path = output / "budget_status.json"

    def save(state, **extra):
        status = dict(state=state, limit_hours=hours, pid=process.pid,
                      elapsed_seconds=time.monotonic() - started,
                      updated_utc=datetime.now(timezone.utc).isoformat(), **extra)
        temporary = status_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, status_path)

    save("running")
    print(f"Time budget: {hours:g} hours; computation will stop {reserve:g}s before the limit. Logs remain visible.", flush=True)
    try:
        result = process.wait(timeout=max(0, work_seconds - (time.monotonic() - started)))
    except subprocess.TimeoutExpired:
        print("Time limit reached. Stopping the experiment and native proof workers; completed rounds are preserved.", flush=True)
        stop_tree(process)
        save("budget_exhausted", note="Partial results only. Excel reflects its last successful refresh; unfinished rounds are excluded. Inspect stale locks before resuming.")
        return 124
    except KeyboardInterrupt:
        # The child is a separate process group so terminal Ctrl+C cannot leave
        # its native workers running after the foreground supervisor exits.
        stop_tree(process)
        save("interrupted", note="Completed checkpoints preserved; inspect stale locks before resuming.")
        return 130
    save("completed" if result == 0 else "failed", exit_code=result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("provide a Python entry point after --")
    return supervise([sys.executable, "-u", *command], args.hours, args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
