"""Train the eight models of the final ensemble and combine them.

The final predictions are written to submissions/final.csv. Models that are already in outputs/ are skipped, so
an interrupted run can be continued with the same command.

Usage: python run_all.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = {
    # name: (script, options)
    "lgb_full": ("train_lgb.py", "--features full --encoding pairs --refit 3"),
    "xgb_full": ("train_xgb.py", "--features full --encoding pairs --refit 3"),
    "lgb_basic_fine": ("train_lgb.py", "--features basic --encoding fine --refit 3"),
    "lgb_basic_none": ("train_lgb.py", "--features basic --encoding none --untuned"),
    "lgb_basic_none_tuned": ("train_lgb.py", "--features basic --encoding none --seed 5 --refit 3"),
    "attn_seed0": ("train_geoattn.py", "--seed 0"),
    "attn_seed30": ("train_geoattn.py", "--seed 30"),
    "attn_encodings": ("train_geoattn.py", "--encoding pairs --seed 10"),
}


def run(script, *options):
    subprocess.run([sys.executable, str(ROOT / "src" / script), *options], check=True)


if __name__ == "__main__":
    for name, (script, options) in MODELS.items():
        if (ROOT / "outputs" / f"{name}_test.npy").exists():
            print(f"{name}: already trained, skipped")
        else:
            run(script, "--name", name, *options.split())
    run("ensemble.py", *MODELS, "--name", "final")
