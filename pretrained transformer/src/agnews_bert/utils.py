# seed device json io
import json
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch


def set_seed(seed: int) -> None:
    # fix python numpy torch cuda seeds
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    # cuda if available else cpu
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(data: Dict[str, Any], filepath: str) -> None:
    # write dict to json file
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)


def load_json(filepath: str) -> Dict[str, Any]:
    # read json file to dict
    with open(filepath, "r") as f:
        return json.load(f)


def ensure_dir(path: str) -> None:
    # mkdir -p
    Path(path).mkdir(parents=True, exist_ok=True)
