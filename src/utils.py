import csv
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Improve run-to-run reproducibility on CUDA backends.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def capture_rng_state() -> Dict[str, object]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Dict[str, object]):
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch_state = state["torch"]
    if isinstance(torch_state, list):
        torch_state = torch.tensor(torch_state, dtype=torch.uint8)
    torch.set_rng_state(torch_state)
    if "torch_cuda" in state and torch.cuda.is_available():
        cuda_state = state["torch_cuda"]
        if isinstance(cuda_state, list) and cuda_state and isinstance(cuda_state[0], list):
            cuda_state = [torch.tensor(s, dtype=torch.uint8) for s in cuda_state]
        torch.cuda.set_rng_state_all(cuda_state)


def save_checkpoint(path: str, payload: Dict[str, object]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: str, map_location="cpu"):
    return torch.load(path, map_location=map_location)


def append_metrics_csv(path: str, row: Dict[str, object]):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_header = not p.exists()
    with open(p, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def read_json(path: str, default):
    p = Path(path)
    if not p.exists():
        return default
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, payload):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def update_assignment_state(state_file: str, exp_name: str, patch: Dict[str, object]):
    state = read_json(state_file, default={"experiments": {}, "updated_at": now_iso()})
    state.setdefault("experiments", {})
    state["experiments"].setdefault(exp_name, {})
    state["experiments"][exp_name].update(patch)
    state["updated_at"] = now_iso()
    write_json(state_file, state)


def should_stop_for_time(start_time: float, hard_limit_seconds: int, guard_seconds: int) -> bool:
    elapsed = time.time() - start_time
    return elapsed >= max(0, hard_limit_seconds - guard_seconds)
