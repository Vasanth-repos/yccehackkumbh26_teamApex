"""Verify frozen Module 3 artifacts and print held-out benchmark summary."""

from __future__ import annotations

import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.prediction.feature_validation import load_module3_config


def main() -> int:
    cfg = load_module3_config()
    rpt_path = REPO_ROOT / str(cfg["datasets"]["artifacts_dir"]) / "frozen" / "model_evaluation_report.json"
    if not rpt_path.exists():
        raise FileNotFoundError("Run scripts/train_module3.py first.")
    rpt = json.loads(rpt_path.read_text(encoding="utf-8"))
    print(json.dumps({
        "ablation": {k: {"auroc": v["macro_ovr_auroc"], "macro_f1": v["macro_f1"], "ece": v["ece"], "coverage": v["coverage"]} for k, v in rpt["heldout_test_ablation"].items()},
        "predictive_lift": rpt["predictive_lift"],
        "test_ood_gate_counts": rpt["test_ood_gate_counts"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
