"""FastAPI Live Oncology Workstation Server for MED-03 V5 Platform (Modules 1-6)."""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import threading
import uuid
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.reporting.orchestrator import PlatformReferenceCache, load_platform_cache, run_full_pipeline
from src.reporting.ui_renderer import render_dashboard_html

app = FastAPI(title="MED-03 Pan-Cancer Genomic Intelligence Workstation", version="5.0.0")

_RUNS_ROOT = REPO_ROOT / "outputs" / "full_pipeline"
_CACHE_LOCK = threading.Lock()
_CACHE: Optional[PlatformReferenceCache] = None
_JOBS: Dict[str, Dict[str, Any]] = {}


def _find_local_plotly() -> Optional[pathlib.Path]:
    try:
        import plotly

        p = pathlib.Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
        return p if p.exists() else None
    except Exception:
        return None


@app.get("/assets/plotly.min.js")
def local_plotly_js() -> FileResponse:
    p = _find_local_plotly()
    if p is None:
        raise HTTPException(status_code=404, detail="Local plotly.min.js asset not found.")
    return FileResponse(p, media_type="application/javascript")


def _get_cache() -> PlatformReferenceCache:
    global _CACHE
    if _CACHE is None:
        with _CACHE_LOCK:
            if _CACHE is None:
                _CACHE = load_platform_cache(REPO_ROOT)
    return _CACHE


def _discover_runs() -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    if not _RUNS_ROOT.exists():
        return runs
    for rpt_file in sorted(_RUNS_ROOT.glob("*/full_pipeline_report.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            d = json.loads(rpt_file.read_text(encoding="utf-8"))
            run_id = rpt_file.parent.name
            sub = (d.get("module3_subtype") or {}).get("predicted_subtype") or "Abstained"
            runs.append({
                "run_id": run_id,
                "sample_id": d.get("sample_id", run_id),
                "label": f"{d.get('sample_id', run_id)} — {sub} ({d.get('assay_type', 'WES')})",
                "path": str(rpt_file),
            })
        except Exception:
            continue
    return runs


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    runs = _discover_runs()
    initial: Optional[Dict[str, Any]] = None
    if runs:
        initial = json.loads(pathlib.Path(runs[0]["path"]).read_text(encoding="utf-8"))
        initial["_run_id"] = runs[0]["run_id"]
    return render_dashboard_html(initial, runs)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "version": "5.0.0", "runs_available": len(_discover_runs())}


@app.get("/api/runs")
def list_runs() -> List[Dict[str, Any]]:
    return [{"run_id": r["run_id"], "sample_id": r["sample_id"], "label": r["label"]} for r in _discover_runs()]


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> JSONResponse:
    rpt_file = _RUNS_ROOT / run_id / "full_pipeline_report.json"
    if not rpt_file.exists():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    data = json.loads(rpt_file.read_text(encoding="utf-8"))
    data["_run_id"] = run_id
    return JSONResponse(data)


@app.post("/api/analyze")
async def start_analysis(
    variant_file: UploadFile = File(...),
    genome_build: str = Form("GRCh37"),
    assay_type: str = Form("WES"),
    sample_id: Optional[str] = Form(None),
    purity: Optional[float] = Form(None),
    cancer_type: Optional[str] = Form(None),
) -> Dict[str, Any]:
    raw_bytes = await variant_file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded variant file is empty.")

    job_id = str(uuid.uuid4())[:8]
    fname = pathlib.Path(variant_file.filename or "uploaded_sample.maf").name
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix=f"med03_ui_{job_id}_"))
    saved_in = tmp_dir / fname
    saved_in.write_bytes(raw_bytes)

    _JOBS[job_id] = {
        "job_id": job_id,
        "status": "running",
        "stage": "Initializing",
        "message": f"Queued {fname}...",
        "percent": 5,
        "report": None,
        "error": None,
    }

    meta: Dict[str, Any] = {"genome_build": genome_build, "assay_type": assay_type}
    if sample_id and sample_id.strip():
        meta["sample_id"] = sample_id.strip()
    if purity is not None:
        meta["tumor_purity"] = float(purity)

    out_dir = _RUNS_ROOT / f"ui_{job_id}_{pathlib.Path(fname).stem.split('.')[0]}"

    def _worker() -> None:
        try:
            cache = _get_cache()

            def _cb(st: str, msg: str, pct: int) -> None:
                _JOBS[job_id].update({"stage": st, "message": msg, "percent": pct})

            rep = run_full_pipeline(
                input_path=saved_in,
                metadata=meta,
                cancer_type=cancer_type,
                output_dir=out_dir,
                n_permutations=100,
                fast_interactive=True,
                cache=cache,
                progress_cb=_cb,
                repo_root=REPO_ROOT,
            )
            rep["_run_id"] = out_dir.name
            _JOBS[job_id].update({"status": "completed", "stage": "Done", "percent": 100, "message": "Analysis complete.", "report": rep})
        except Exception as exc:
            _JOBS[job_id].update({"status": "failed", "stage": "Error", "error": str(exc), "message": str(exc)})

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id, "status": "running"}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> Dict[str, Any]:
    if job_id not in _JOBS:
        raise HTTPException(status_code=404, detail="Job ID not found.")
    return _JOBS[job_id]


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8050)
