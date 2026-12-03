"""A9: layer choice on the held-out screen and device layout of the queue."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_scale import choose_layer  # noqa: E402
from run_scale_all import device_args  # noqa: E402


def _row(post_n1, base_n1, cells):
    return {"post_clean": [0.9, post_n1], "base": [0.8, base_n1], "cells": cells}


def test_choose_layer_takes_the_best_recovery_within_the_tolerance():
    g = math.e  # gap of 1 nat
    rows = [_row(2.0, 2.0 * g, {"steer|0": [0.90, 2.0 * g ** 0.3], "steer|1": [0.85, 2.0 * g ** 0.9],
                                "steer|2": [0.89, 2.0 * g ** 0.6]})]
    layer, feasible, rec, dvm = choose_layer(rows, [0, 1, 2], 0.02)
    assert layer == 2 and feasible and abs(rec[1] - 0.9) < 1e-9 and abs(dvm[1] + 0.05) < 1e-9
    layer, feasible, _, _ = choose_layer([_row(2.0, 2.0 * g, {"steer|0": [0.5, 3.0]})], [0], 0.02)
    assert layer == 0 and not feasible


def test_device_layout():
    assert device_args(2) == ["--post_devices", "cuda:0", "--base_devices", "cuda:1"]
    assert device_args(4) == ["--post_devices", "cuda:0,cuda:1", "--base_devices", "cuda:2,cuda:3"]
