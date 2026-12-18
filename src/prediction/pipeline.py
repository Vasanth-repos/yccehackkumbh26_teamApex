"""End-to-end Module 3 inference pipeline (Task 20): run_module3(...)."""

from __future__ import annotations

import json
import pathlib
import time
from typing import Any, Dict, Optional

from src.pathways.pipeline import run_module2
from src.prediction.feature_validation import load_module3_config
from src.prediction.inference import FrozenModule3Bundle, load_frozen_bundle, predict_from_frozen_bundle
from src.prediction.visualization import generate_patient_prediction_plots
from src.schemas.prediction_results import Module3PredictionResult
from src.signatures.pipeline import run_module1

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _coerce_result_dict(obj: Any, default_file: str) -> Optional[Dict[str, Any]]:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if isinstance(obj, (str, pathlib.Path)):
        p = pathlib.Path(obj)
        if p.is_dir():
            p = p / default_file
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def run_module3(
    module1_result: Any = None,
    module2_result: Any = None,
    metadata: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any] | str | pathlib.Path] = None,
    input_path: Optional[str | pathlib.Path] = None,
    output_dir: Optional[str | pathlib.Path] = None,
    frozen_bundle: Optional[FrozenModule3Bundle] = None,
    repo_root: Optional[str | pathlib.Path] = None,
) -> Module3PredictionResult:
    """Execute frozen V5 Module 3 subtype inference from Module 1+2 outputs or raw MAF/VCF."""
    t0 = time.perf_counter()
    root = pathlib.Path(repo_root).resolve() if repo_root else _REPO_ROOT
    meta = dict(metadata or {})

    if isinstance(config, (str, pathlib.Path)):
        cfg = load_module3_config(config)
    elif config is None:
        cfg = load_module3_config()
    else:
        cfg = dict(config)

    frozen_dir = root / str(cfg.get("datasets", {}).get("artifacts_dir", "artifacts/module3")) / "frozen"
    bundle = frozen_bundle or load_frozen_bundle(frozen_dir)

    m1_dict = _coerce_result_dict(module1_result, "module1_result.json")
    m2_dict = _coerce_result_dict(module2_result, "module2_result.json")

    if input_path is not None and (m1_dict is None or m2_dict is None):
        sub_out = pathlib.Path(output_dir) if output_dir else None
        if m1_dict is None:
            m1_res = run_module1(
                input_path=input_path,
                metadata=meta,
                output_dir=(sub_out / "module1_upstream") if sub_out else None,
            )
            m1_dict = m1_res.to_dict()
        if m2_dict is None:
            m2_res = run_module2(
                input_path=input_path,
                metadata=meta,
                n_permutations=0,
                output_dir=(sub_out / "module2_upstream") if sub_out else None,
            )
            m2_dict = m2_res.to_dict()

    sample_id = str(
        meta.get("sample_id")
        or (m1_dict or {}).get("sample_id")
        or (m2_dict or {}).get("sample_id")
        or "UNKNOWN_SAMPLE"
    )
    genome_build = str(
        meta.get("genome_build")
        or (m1_dict or {}).get("genome_build")
        or (m2_dict or {}).get("genome_build")
        or "GRCh37"
    )

    elapsed_pre = round(time.perf_counter() - t0, 4)
    res = predict_from_frozen_bundle(
        bundle=bundle,
        sample_id=sample_id,
        m1_dict=m1_dict,
        m2_dict=m2_dict,
        genome_build=genome_build,
        exec_seconds=elapsed_pre,
    )

    out_files: Dict[str, Optional[str]] = {}
    if output_dir is not None:
        out_p = pathlib.Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        if cfg.get("output", {}).get("generate_plots", True):
            p_files = generate_patient_prediction_plots(res, out_p / "plots")
            out_files.update(p_files)
        res.execution_time_seconds = round(time.perf_counter() - t0, 4)
        res.output_files = out_files
        res_json = out_p / "module3_result.json"
        out_files["module3_result_json"] = str(res_json)
        res.output_files = out_files
        res_json.write_text(json.dumps(res.to_dict(), indent=2), encoding="utf-8")

    return res
