"""HTML template injector & dynamic benchmark loader for offline and live FastAPI dashboards."""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List, Optional

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_TEMPLATE_PATH = _REPO_ROOT / "app" / "dashboard_template.html"


def load_benchmark_summary(repo_root: Optional[pathlib.Path] = None) -> Dict[str, Any]:
    """Load real measured benchmark metrics from M1, M2, and M3 frozen JSON artifacts."""
    root = pathlib.Path(repo_root).resolve() if repo_root else _REPO_ROOT
    summary: Dict[str, Any] = {"module1": None, "module2": None, "module3": None}

    m1_p = root / "outputs" / "module1" / "benchmark_report.json"
    if m1_p.exists():
        m1_raw = json.loads(m1_p.read_text(encoding="utf-8"))
        summary["module1"] = {
            "benchmark_a": (m1_raw.get("benchmark_a") or {}).get("overall") or m1_raw.get("benchmark_a"),
            "benchmark_b": (m1_raw.get("benchmark_b") or {}).get("overall") or m1_raw.get("benchmark_b"),
        }

    m2_p = root / "outputs" / "module2" / "benchmark_report.json"
    if m2_p.exists():
        m2_raw = json.loads(m2_p.read_text(encoding="utf-8"))
        summary["module2"] = {
            "n_permutations": m2_raw.get("n_permutations"),
            "total_cases": m2_raw.get("total_cases"),
            "ablation_comparison": m2_raw.get("ablation_comparison"),
        }

    m3_p = root / "artifacts" / "module3" / "frozen" / "model_evaluation_report.json"
    if m3_p.exists():
        m3_raw = json.loads(m3_p.read_text(encoding="utf-8"))
        summary["module3"] = {
            "cohort_summary": m3_raw.get("cohort_summary"),
            "split_summary": m3_raw.get("split_summary"),
            "feature_dimensions": m3_raw.get("feature_dimensions"),
            "calibration_dev_summary": {
                k: v for k, v in (m3_raw.get("calibration_dev_summary") or {}).items() if k != "dev_reliability_bins"
            },
            "heldout_test_ablation": {
                k: {
                    mk: mv
                    for mk, mv in d.items()
                    if mk not in ("confusion_matrix", "reliability_bins")
                }
                for k, d in (m3_raw.get("heldout_test_ablation") or {}).items()
            },
            "predictive_lift": m3_raw.get("predictive_lift"),
            "test_ood_gate_counts": m3_raw.get("test_ood_gate_counts"),
        }
    return summary


def render_dashboard_html(
    initial_report: Optional[Dict[str, Any]],
    available_runs: Optional[List[Dict[str, Any]]] = None,
    template_path: Optional[pathlib.Path] = None,
    benchmark_data: Optional[Dict[str, Any]] = None,
) -> str:
    """Render standalone HTML injecting JSON safely without breaking ``</script>`` tags."""
    tpl = (template_path or _TEMPLATE_PATH).read_text(encoding="utf-8")
    bench = benchmark_data if benchmark_data is not None else load_benchmark_summary(_REPO_ROOT)
    safe_rep = json.dumps(initial_report).replace("</", "<\\/")
    safe_runs = json.dumps(available_runs or []).replace("</", "<\\/")
    safe_bench = json.dumps(bench).replace("</", "<\\/")
    return (
        tpl.replace("__INITIAL_REPORT_JSON__", safe_rep)
        .replace("__AVAILABLE_RUNS_JSON__", safe_runs)
        .replace("__BENCHMARK_DATA_JSON__", safe_bench)
    )


def write_standalone_dashboard_html(
    report: Dict[str, Any],
    output_html: pathlib.Path,
) -> pathlib.Path:
    """Save a self-contained single-file interactive oncology HTML dashboard."""
    output_html.parent.mkdir(parents=True, exist_ok=True)
    runs = [{
        "run_id": report.get("sample_id", "SAMPLE"),
        "sample_id": report.get("sample_id", "SAMPLE"),
        "label": f"{report.get('sample_id', 'SAMPLE')} ({report.get('assay_type', 'WES')})",
    }]
    html = render_dashboard_html(report, runs)
    output_html.write_text(html, encoding="utf-8")
    return output_html
