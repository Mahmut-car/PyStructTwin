"""Hierarchical 3-stage ML damage detector, story localizer, and severity estimator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import train_test_split


FEATURE_COLUMNS: list[str] = (
    [f"df{m}_rel" for m in range(1, 4)]
    + [f"mac_loss_{m}" for m in range(1, 4)]
    + [f"dcurv_m{m}_s{s}" for m in range(1, 4) for s in range(1, 11)]
    + [f"curv_spike_ratio_m{m}" for m in range(1, 4)]
)


@dataclass
class DiagnosisReport:
    """Structured structural health diagnosis for one inspection window."""

    is_damaged: bool
    damage_probability: float
    damaged_story: int
    story_confidence: float
    estimated_severity_pct: float


class StructuralDamageDiagnoser:
    """Three-stage physics-informed SHM diagnostic model."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.detector = RandomForestClassifier(
            n_estimators=250,
            max_depth=12,
            class_weight="balanced",
            random_state=random_state,
        )
        self.localizer = ExtraTreesClassifier(
            n_estimators=350,
            random_state=random_state,
        )
        self.severity_regressor = RandomForestRegressor(
            n_estimators=250,
            max_depth=14,
            random_state=random_state,
        )

    def fit(self, df: pd.DataFrame) -> "StructuralDamageDiagnoser":
        """Fit detection, localization, and severity stages on labeled physics features."""
        X_all = df[FEATURE_COLUMNS].to_numpy(dtype=float)
        y_dmg = df["is_damaged"].to_numpy(dtype=int)
        self.detector.fit(X_all, y_dmg)

        damaged_df = df[df["is_damaged"] == 1]
        X_dmg = damaged_df[FEATURE_COLUMNS].to_numpy(dtype=float)
        y_story = damaged_df["damaged_story"].to_numpy(dtype=int)
        y_sev = damaged_df["severity_pct"].to_numpy(dtype=float)

        self.localizer.fit(X_dmg, y_story)
        self.severity_regressor.fit(X_dmg, y_sev)
        return self

    def predict_single(self, features: dict[str, float]) -> DiagnosisReport:
        """Diagnose a single feature dictionary produced by extract_damage_features."""
        row = np.array([[features[col] for col in FEATURE_COLUMNS]], dtype=float)
        dmg_prob = float(self.detector.predict_proba(row)[0, 1])
        is_damaged = dmg_prob >= 0.5

        if not is_damaged:
            return DiagnosisReport(
                is_damaged=False,
                damage_probability=round(dmg_prob, 4),
                damaged_story=0,
                story_confidence=round(1.0 - dmg_prob, 4),
                estimated_severity_pct=0.0,
            )

        story_probs = self.localizer.predict_proba(row)[0]
        best_idx = int(np.argmax(story_probs))
        pred_story = int(self.localizer.classes_[best_idx])
        story_conf = float(story_probs[best_idx])
        pred_sev = float(np.clip(self.severity_regressor.predict(row)[0], 0.0, 100.0))

        return DiagnosisReport(
            is_damaged=True,
            damage_probability=round(dmg_prob, 4),
            damaged_story=pred_story,
            story_confidence=round(story_conf, 4),
            estimated_severity_pct=round(pred_sev, 2),
        )

    def predict_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run hierarchical diagnosis across all rows of a feature DataFrame."""
        reports = [
            self.predict_single(row)
            for row in df[FEATURE_COLUMNS].to_dict(orient="records")
        ]
        return pd.DataFrame([r.__dict__ for r in reports])

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "detector": self.detector,
            "localizer": self.localizer,
            "severity_regressor": self.severity_regressor,
            "random_state": self.random_state,
        }
        joblib.dump(payload, out)

    @staticmethod
    def load(path: str | Path) -> "StructuralDamageDiagnoser":
        payload = joblib.load(Path(path))
        obj = StructuralDamageDiagnoser(random_state=payload["random_state"])
        obj.detector = payload["detector"]
        obj.localizer = payload["localizer"]
        obj.severity_regressor = payload["severity_regressor"]
        return obj


def train_and_evaluate(
    dataset_path: str | Path = "data/processed/shm_dataset.csv",
    model_out_path: str | Path = "models/pystructtwin_diagnoser.joblib",
) -> dict[str, float]:
    """Train on 80% stratified split, evaluate on 20% holdout, and persist model."""
    df = pd.read_csv(dataset_path)
    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=42,
        stratify=df["damaged_story"],
    )
    test_df = test_df.reset_index(drop=True
    )

    model = StructuralDamageDiagnoser(random_state=42).fit(train_df)
    preds = model.predict_dataframe(test_df)

    det_acc = float(accuracy_score(test_df["is_damaged"], preds["is_damaged"]))

    healthy_mask = test_df["is_damaged"] == 0
    thermal_fp_rate = float(preds.loc[healthy_mask, "is_damaged"].mean())

    dmg_mask = test_df["is_damaged"] == 1
    true_stories = test_df.loc[dmg_mask, "damaged_story"].to_numpy()
    pred_stories = preds.loc[dmg_mask, "damaged_story"].to_numpy()

    loc_acc = float(accuracy_score(true_stories, pred_stories))
    adj_loc_acc = float(np.mean(np.abs(true_stories - pred_stories) <= 1))
    sev_mae = float(
        mean_absolute_error(
            test_df.loc[dmg_mask, "severity_pct"],
            preds.loc[dmg_mask, "estimated_severity_pct"],
        )
    )

    model.save(model_out_path)

    metrics = {
        "detection_accuracy": round(det_acc, 4),
        "thermal_false_positive_rate": round(thermal_fp_rate, 4),
        "story_localization_accuracy": round(loc_acc, 4),
        "adjacent_story_accuracy": round(adj_loc_acc, 4),
        "severity_mae_pct": round(sev_mae, 2),
    }
    return metrics


if __name__ == "__main__":
    results = train_and_evaluate()
    print("=== PyStructTwin Day 6 Holdout Evaluation (64 Unseen Scenarios) ===")
    for k, v in results.items():
        print(f"  {k:<30}: {v}")
