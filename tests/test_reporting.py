from pathlib import Path
from src.reporting.report_generator import (
    build_inspection_report,
    render_markdown_report,
    save_report,
)


def test_report_generation_and_save(tmp_path: Path):
    payload = build_inspection_report(
        temperature_c=42.0,
        base_freqs_hz=[0.938, 2.75],
        identified_freqs_hz=[0.903, 2.661],
        curv_spike_ratio=12.22,
        is_damaged=True,
        damaged_story=1,
        damage_probability=0.98,
        predicted_severity_pct=42.2,
        mems_16bit=True,
        excitation_seed=36,
    )
    assert payload["status"] == "CRITICAL"
    assert payload["diagnosis"]["damaged_story"] == 1

    md = render_markdown_report(payload)
    assert "Story 1" in md
    assert "42.2%" in md

    json_p, md_p = save_report(payload, out_dir=tmp_path)
    assert json_p.exists() and md_p.exists()
