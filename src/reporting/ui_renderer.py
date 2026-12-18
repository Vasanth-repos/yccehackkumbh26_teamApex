"""HTML template injector producing standalone offline & live FastAPI dashboards."""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List, Optional

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_TEMPLATE_PATH = _REPO_ROOT / "app" / "dashboard_template.html"


def render_dashboard_html(
    initial_report: Optional[Dict[str, Any]],
    available_runs: Optional[List[Dict[str, Any]]] = None,
    template_path: Optional[pathlib.Path] = None,
) -> str:
    """Render standalone HTML injecting JSON safely without breaking ``</script>`` tags."""
    tpl = (template_path or _TEMPLATE_PATH).read_text(encoding="utf-8")
    safe_rep = json.dumps(initial_report).replace("</", "<\\/")
    safe_runs = json.dumps(available_runs or []).replace("</", "<\\/")
    return (
        tpl.replace("__INITIAL_REPORT_JSON__", safe_rep)
        .replace("__AVAILABLE_RUNS_JSON__", safe_runs)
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
