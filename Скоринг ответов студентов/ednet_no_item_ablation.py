"""Seed-42 ablation: same heterogeneous stream, but exact item IDs zeroed."""
import sys
from pathlib import Path

import numpy as np
import torch

import ednet_heterogeneous_repeats as experiment

if __name__ == "__main__":
    torch.set_num_threads(2)
    input_path, output_root = sys.argv[1:3]
    experiment.MODES = ("heterogeneous_no_item",)
    data = np.load(input_path)
    for seed in map(int, sys.argv[3:] or [42]):
        experiment.run_one(data, input_path, Path(output_root), seed)

