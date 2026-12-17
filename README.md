# PyStructTwin

Physics-informed Structural Health Monitoring (SHM) digital twin combining finite-element modal dynamics, operational modal analysis (FDD), thermal-invariant mode shape curvature features, and a 3-stage machine learning diagnoser.

## Pipeline Architecture

1. **Physics Engine (`src/physics_engine/building_fem.py`)**
   Models a 10-story shear building with ambient random excitation, uniform thermal softening, and localized story-level stiffness loss.
2. **Sensor Quantization (`src/validation/benchmark_validator.py`)**
   Optionally applies 16-bit ADC quantization matching an ADXL355 (±2g) MEMS accelerometer.
3. **Operational Modal Analysis (`src/modal_analysis/fdd.py`)**
   Recovers natural frequencies and mode shapes blindly from floor acceleration time series via Frequency Domain Decomposition (Welch CPSD SVD).
4. **Feature Extraction (`src/dataset/generate_scenarios.py`)**
   Computes discrete mode shape curvature shifts (`|d^2 phi|`) across stories, isolating local hinges while remaining invariant to uniform ambient temperature changes.
5. **Hierarchical Diagnosis (`src/ml/damage_diagnoser.py`)**
   Runs binary anomaly detection, story localization (1-10), and stiffness-loss severity regression.
6. **Dashboard & Reporting (`dashboard/app.py`, `src/reporting/report_generator.py`)**
   Interactive Streamlit interface for real-time inspection and automated Markdown/JSON report generation.

## Quickstart

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    pytest -v
    streamlit run dashboard/app.py

## Current Scope and Known Limitations (v1)

- Simplified 1D 10-story shear-building formulation (does not yet model 3D torsion or coupled flexural-shear walls).
- Assumes one sensor channel per floor (10 sensors total).
- Evaluates single-story linear stiffness reduction rather than progressive multi-story cracking or soil-structure interaction.
- Model weights are trained on synthetic simulation data and require baseline calibration before field deployment on a real structure.

## License

MIT
