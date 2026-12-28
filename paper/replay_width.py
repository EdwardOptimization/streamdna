"""CPU-only regeneration of the two 64-world width sweeps. Run from the repo root."""

import importlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
import numpy as np


def replay(version, demo, result, workers):
    sys.path.insert(0, str(next(Path("demos").glob(demo)).resolve()))
    mod = importlib.import_module(f"audit_v{version}_full")
    path = next(Path("results").glob(result))
    ref = json.loads((path / f"audit_v{version}_full_5090.json").read_text())
    # MECH_CPP still points to the original source. Redirect shared objects only.
    with tempfile.TemporaryDirectory() as build:
        mod.DEMO_DIR = build
        mod.compile_mech_libs()
        for arm, stages in ref["width_scaling"].items():
            seeds = [
                json.loads((path / f"lineage_{arm}_s{s}.json").read_text())
                for s in (101, 202, 303)
            ]
            for stage, configs in reversed(stages.items()):
                scores = {}
                for cfg, expected in configs.items():
                    n, h = map(int, re.fullmatch(r"n(\d+)h(\d+)", cfg).groups())
                    values = []
                    for lineage in seeds:
                        row = lineage["stages"][stage]
                        dna = np.fromfile(path / row["ckpt"], dtype=np.float32)
                        out = mod.run_mech_batch(
                            arm == "dendrite",
                            0,
                            dna,
                            dna,
                            row["H"],
                            row["H"],
                            int(stage[1:]),
                            n_worlds=64,
                            n_max=n,
                            n_hid=h,
                            workers=workers,
                        )
                        values.append(out["fit_mean"])
                    scores[cfg] = np.array(values)
                    print(
                        version,
                        arm,
                        stage,
                        cfg,
                        *values,
                        "local",
                        np.mean(values),
                        np.std(values, ddof=1),
                        "sealed",
                        expected,
                        flush=True,
                    )
                diff = scores["n64h8"] - scores["n48h0"]
                print(
                    version, arm, stage, diff, diff.mean(), diff.std(ddof=1), flush=True
                )


if __name__ == "__main__":
    for args in [
        (94, "27_streamdna_v94*", "28_streamdna_v94*"),
        (93, "26_streamdna_v93*", "27_streamdna_v93*"),
    ]:
        replay(*args, workers=12)
