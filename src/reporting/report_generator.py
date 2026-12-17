"""Generate structured Markdown and JSON engineering inspection reports."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


def build_inspection_report(
    *,
    temperature_c: float,
    base_freqs_hz: list[float],
    identified_freqs_hz: list[float],
    curv_spike_ratio: float,
    is_damaged: bool,
    damaged_story: int | None,
    damage_probability: float,
    predicted_severity_pct: float,
    mems_16bit: bool,
    excitation_seed: int,
) -> dict[str, Any]:
    df1_pct = ((identified_freqs_hz[0] - base_freqs_hz[0]) / base_freqs_hz[0]) * 100.0
    if is_damaged and predicted_severity_pct >= 30.0:
        action = f"Immediate structural inspection required at Story {damaged_story}."
        status = "CRITICAL"
    elif is_damaged:
        action = f"Schedule targeted visual and NDE inspection at Story {damaged_story}."
        status = "WARNING"
    else:
        action = "Continue routine ambient monitoring."
        status = "HEALTHY"

    return {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "status": status,
        "recommended_action": action,
        "environment": {
            "ambient_temperature_c": round(float(temperature_c), 2),
            "mems_16bit_quantized": bool(mems_16bit),
            "excitation_seed": int(excitation_seed),
        },
        "modal_parameters": {
            "baseline_f1_hz": round(float(base_freqs_hz[0]), 4),
            "identified_f1_hz": round(float(identified_freqs_hz[0]), 4),
            "f1_shift_pct": round(float(df1_pct), 2),
            "identified_f2_hz": round(float(identified_freqs_hz[1]), 4),
            "curvature_spike_ratio_m1": round(float(curv_spike_ratio), 2),
        },
        "diagnosis": {
            "is_damaged": bool(is_damaged),
            "damaged_story": int(damaged_story) if (is_damaged and damaged_story) else None,
            "damage_probability": round(float(damage_probability), 4),
            "estimated_stiffness_loss_pct": round(float(predicted_severity_pct), 2) if is_damaged else 0.0,
        },
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    env = payload["environment"]
    mp = payload["modal_parameters"]
    diag = payload["diagnosis"]
    story_txt = f"Story {diag['damaged_story']}" if diag["damaged_story"] else "None"

    return f"""# PyStructTwin — Structural Health Assessment Report

**Generated:** {payload['generated_at_utc']}  
**Status:** {payload['status']}  
**Recommended Action:** {payload['recommended_action']}

## 1. Test Conditions
- Ambient temperature: {env['ambient_temperature_c']} °C
- 16-bit MEMS quantization (ADXL355 ±2g): {"Enabled" if env['mems_16bit_quantized'] else "Disabled"}
- Ambient excitation seed: {env['excitation_seed']}

## 2. Modal Identification (FDD / Welch CPSD SVD)
| Metric | Value |
| :--- | :--- |
| Baseline Mode 1 (f1, 20 °C) | {mp['baseline_f1_hz']:.4f} Hz |
| Identified Mode 1 (f1) | {mp['identified_f1_hz']:.4f} Hz ({mp['f1_shift_pct']:+.2f}%) |
| Identified Mode 2 (f2) | {mp['identified_f2_hz']:.4f} Hz |
| Mode 1 Curvature Spike Ratio | {mp['curvature_spike_ratio_m1']:.2f}x |

## 3. Hierarchical AI Diagnosis
- Damage detected: {"Yes" if diag['is_damaged'] else "No"}
- Localized story: {story_txt}
- Estimated stiffness loss: {diag['estimated_stiffness_loss_pct']:.1f}%
- Damage probability: {diag['damage_probability'] * 100:.1f}%

## 4. Scope Note
Results are produced by the PyStructTwin v1 10-story shear-building digital twin assuming one triaxial accelerometer per floor and linear single-story stiffness loss. Field deployment requires site-specific baseline calibration.
"""


def save_report(payload: dict[str, Any], out_dir: Path | str = "reports") -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "latest_inspection_report.json"
    md_path = out / "latest_inspection_report.md"
    json_path.write_text(json.dumps(payload, indent=2))
    md_path.write_text(render_markdown_report(payload))
    return json_path, md_path
