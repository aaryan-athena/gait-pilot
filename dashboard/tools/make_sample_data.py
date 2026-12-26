"""Write public/sample-data.json: made-up walks to demonstrate the dashboard.

Nothing here was measured from a person. The numbers are random around a
personal normal; the headlines, statuses and flags are then produced by the
project's own rules (gaitscreen.flagging and gaitscreen.reporting.plain), with
each walk compared with that resident's earlier walks.

    PYTHONPATH=src python dashboard/tools/make_sample_data.py --end 2027-01-03

Delete public/sample-data.json to take the sample off the dashboard.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from gaitscreen.config import Config
from gaitscreen.flagging import engine
from gaitscreen.reporting.plain import summarise
from gaitscreen.types import QualityReport, SessionMetrics

OUT = Path(__file__).resolve().parents[1] / "public" / "sample-data.json"
IST = timezone(timedelta(hours=5, minutes=30))

# Day-to-day (sd, largest departure) around a resident's own normal. Kept
# inside flagging.trend.minimum_detectable_change, so a stable resident stays
# stable. Real walks vary more than this.
NOISE = {
    "gait_speed_mps": (0.012, 0.024),
    "cadence_spm": (0.9, 1.9),
    "stride_time_cv_pct": (0.2, 0.45),
    "step_length_asymmetry_pct": (0.6, 1.4),
    "double_support_pct": (0.4, 0.95),
    "trunk_ap_sway_norm": (0.002, 0.0045),
}
# How far a dip moves each measure.
DIP = {
    "gait_speed_mps": -0.27, "cadence_spm": -11.0, "stride_time_cv_pct": 1.9,
    "step_length_asymmetry_pct": 4.5, "double_support_pct": 4.0,
    "trunk_ap_sway_norm": 0.018,
}
# resident number -> {days before the end date: share of the full dip}
DIPS = {7: {7: 1.0, 6: 0.8}, 14: {4: 0.9}}


def build(end: date, days: int, residents: int, seed: int) -> dict:
    cfg = Config.load()
    rng = np.random.default_rng(seed)
    walks = []
    for n in range(1, residents + 1):
        normal = {
            "gait_speed_mps": rng.uniform(1.04, 1.24),
            "cadence_spm": rng.uniform(100, 114),
            "stride_time_cv_pct": rng.uniform(1.7, 2.4),
            "step_length_asymmetry_pct": rng.uniform(2.2, 5.0),
            "double_support_pct": rng.uniform(27, 32),
            "trunk_ap_sway_norm": rng.uniform(0.045, 0.07),
        }
        minute_of_day = rng.integers(8 * 60, 17 * 60)
        history: list[dict] = []
        for back in range(days - 1, -1, -1):
            depth = DIPS.get(n, {}).get(back, 0.0)
            values = {}
            for key, centre in normal.items():
                sd, limit = NOISE[key]
                values[key] = float(centre + np.clip(rng.normal(0, sd), -limit, limit)
                                    + depth * DIP[key])
            at = datetime.combine(end - timedelta(days=back), datetime.min.time(), IST) \
                + timedelta(minutes=int(minute_of_day + rng.integers(-40, 41)),
                            seconds=int(rng.integers(0, 60)))
            walks.append(_walk(n, at, values, history, cfg, rng))
    walks.sort(key=lambda w: w["created_at"], reverse=True)
    return {
        "device": {"id": "sample", "site": "Sample data",
                   "note": f"Made-up walks for {residents} residents over {days} days, "
                           "for demonstration. Not measured from anyone."},
        "walks": walks,
    }


def _walk(n: int, at: datetime, values: dict, history: list, cfg, rng) -> dict:
    valid = int(rng.integers(11, 18))
    total = valid + int(rng.integers(0, 4))
    stride_s = 120.0 / values["cadence_spm"]
    metrics = SessionMetrics(
        **values, step_time_asymmetry_pct=values["step_length_asymmetry_pct"] * 0.7,
        stride_time_mean_s=stride_s,
        stride_time_sd_s=stride_s * values["stride_time_cv_pct"] / 100,
        n_strides_total=total, n_strides_valid=valid, n_passes=2)
    quality = QualityReport(score=float(rng.uniform(0.80, 0.95)), low_confidence=False)
    flags = engine.evaluate(metrics, quality, pd.DataFrame(history), cfg,
                            view_kind="sagittal")
    duration = total * stride_s / 2 + float(rng.uniform(4, 8))
    plain = summarise(SimpleNamespace(
        metrics=metrics, quality=quality, flags=flags,
        diagnostics=SimpleNamespace(no_coherent_person=False, blockers=[]),
        analysis=SimpleNamespace(view=SimpleNamespace(kind="sagittal"), passes=[0, 1],
                                 cycle_summary={"n_valid": valid}),
        extraction=SimpleNamespace(info=SimpleNamespace(duration_s=duration)),
    ), cfg)
    history.append({"session_date": pd.Timestamp(at), "low_confidence": 0,
                    "baseline_eligible": 1, "n_strides_valid": valid,
                    "view_kind": "sagittal", **values})
    kept = {k: v for k, v in asdict(metrics).items()
            if k not in ("unavailable", "low_confidence_metrics", "lower_bounds")}
    return _round({
        "_id": f"sample-{n:02d}-{at:%Y%m%d}",
        "sample": True,
        "resident": f"Resident {n:02d}",
        "created_at": at.isoformat(),
        "duration_s": duration,
        "trigger": "sample",
        "algo_version": "sample data",
        "summary": {"headline": plain.headline, "detail": plain.sub_headline,
                    "tone": plain.tone, "view": "sagittal", "strides_valid": valid,
                    "quality_score": quality.score, "low_confidence": False,
                    "baseline_eligible": True},
        "metrics": kept,
        "cards": [{"key": c.key, "name": c.name, "status": c.status,
                   "value": c.value_text, "note": c.note} for c in plain.cards],
        "flags": [{"code": f.code, "severity": f.severity, "message": f.message}
                  for f in flags.flags],
    })


def _round(value):
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_round(v) for v in value]
    return round(value, 4) if isinstance(value, float) else value


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--end", type=date.fromisoformat, required=True, help="last day, YYYY-MM-DD")
    p.add_argument("--days", type=int, default=21)
    p.add_argument("--residents", type=int, default=20)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    data = build(a.end, a.days, a.residents, a.seed)
    OUT.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(f"Wrote {len(data['walks'])} walks to {OUT}")


if __name__ == "__main__":
    main()
