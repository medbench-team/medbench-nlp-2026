"""Run the 013 matrix on a single GPU. A restart retains the original deadline."""
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

from medbench.eval import config_hash, list_runs
from rumed.lora import APPROACH, EPOCHS, MODELS, candidate, params_for


def pending():
    done = {(m.task, m.config_hash) for m in list_runs() if m.approach == APPROACH and m.role == "tune"}
    for task in EPOCHS:
        for key in MODELS:
            model = candidate(key)
            digest = config_hash(APPROACH, model.checkpoint, params_for(task, model))
            if (task, digest) not in done:
                yield task, key


def main():
    logs = Path("logs")
    logs.mkdir(exist_ok=True)
    lock = (logs / "lora.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    start = logs / "lora-start"
    if not start.exists():
        start.write_text(str(int(time.time())))
    deadline = int(start.read_text()) + 9500
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
    for task, key in pending():
        left = deadline - time.time()
        if left < 60:
            break
        print(time.strftime("%FT%T"), task, key, "remaining seconds", int(left), flush=True)
        with (logs / f"lora-{task}-{key}.log").open("a") as output:
            try:
                result = subprocess.run([sys.executable, "-u", "-m", "rumed.lora", task, key],
                                        stdout=output, stderr=subprocess.STDOUT, timeout=left, env=env)
            except subprocess.TimeoutExpired:
                print("Budget reached", flush=True)
                break
        print(task, key, "exit", result.returncode, flush=True)
    remaining = list(pending())
    print("Unfinished", remaining, flush=True)
    return int(bool(remaining))


if __name__ == "__main__":
    sys.exit(main())
