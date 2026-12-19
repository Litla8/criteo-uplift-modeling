"""Create the small, committed demo bundle used by Streamlit Community Cloud (and Docker).

Raw data, processed splits and models/ are git-ignored. The hosted app still needs models to
score users and the binned test results to simulate campaigns, so this copies just enough:

    demo/models/   3 uplift models, reference.json, policy_aggregates.parquet, ab_reference.json (~6 MB)
    demo/metrics/  segments.json, policy.json, test_evaluation.json, experiment_estimates.json
    demo/data/     sample_users.csv: 2,000 test users, features only (no outcomes, no treatment)

It also pins app/requirements.txt to the library versions installed right now, because pickled
scikit-learn / LightGBM models must be loaded with the versions that saved them.

    python -m src.export_artifacts
    python -m src.make_demo_bundle
"""
from __future__ import annotations

import shutil
import sys
from importlib.metadata import version

from src.config import PROJECT_ROOT, load_config
from src.datasets import load_split
from src.scoring import MODEL_FILES

APP_PACKAGES = ["streamlit", "altair", "pandas", "numpy", "scipy", "pyarrow", "scikit-learn", "lightgbm", "joblib", "pyyaml"]
ARTIFACTS = [*MODEL_FILES.values(), "reference.json", "policy_aggregates.parquet", "ab_reference.json"]
METRICS = ["segments.json", "policy.json", "test_evaluation.json", "experiment_estimates.json"]


def main(n_users: int = 2000):
    cfg = load_config()
    demo = PROJECT_ROOT / "demo"
    for d in ("models", "metrics", "data"):
        (demo / d).mkdir(parents=True, exist_ok=True)
    for a in ARTIFACTS:
        src = cfg["paths"]["models_dir"] / a
        if not src.exists():
            sys.exit(f"{src} missing: run the pipeline and `python -m src.export_artifacts` first")
        shutil.copy(src, demo / "models" / a)
    for f in METRICS:
        shutil.copy(cfg["paths"]["reports_dir"] / "metrics" / f, demo / "metrics" / f)
    feats = cfg["columns"]["features"]
    users = load_split("test", dev=False)[feats].sample(n_users, random_state=42)
    users.insert(0, "user_id", [f"u{i:05d}" for i in range(n_users)])
    users.to_csv(demo / "data" / "sample_users.csv", index=False, float_format="%.9g")

    pins = [f"{p}=={version(p)}" for p in APP_PACKAGES]
    (PROJECT_ROOT / "app" / "requirements.txt").write_text(
        "# Streamlit Community Cloud dependencies (pinned by src/make_demo_bundle.py to match the bundled models)\n"
        + "\n".join(pins) + "\n", encoding="utf-8")
    py = f"{sys.version_info.major}.{sys.version_info.minor}"
    (demo / "README.md").write_text(
        f"# Demo bundle for the hosted app\n\nCreated by `python -m src.make_demo_bundle` with Python {py}.\n"
        f"Select **Python {py}** in Streamlit Cloud's advanced settings so the pinned packages in `app/requirements.txt` install cleanly.\n\n"
        "`data/sample_users.csv` holds 2,000 users' anonymised features from the Criteo Uplift v2.1 test split "
        "(CC BY-NC-SA 4.0, Criteo AI Lab; see `data/README.md`). `models/policy_aggregates.parquet` holds only "
        "binned sums over 4.19M test users, no individual records.\n", encoding="utf-8")
    size = sum(f.stat().st_size for f in demo.rglob("*") if f.is_file()) / 1e6
    print(f"demo bundle: {size:.1f} MB; app/requirements.txt pinned: {', '.join(pins)}; Python {py}")


if __name__ == "__main__":
    main()
