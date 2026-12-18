from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, classification_report,
    cohen_kappa_score, f1_score, mean_absolute_error, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = PROJECT_DIR.parent
PROJECT_DATA_DIR = PROJECT_DIR / "data" / "petfinder-tabular"
WORKSPACE_DATA_DIR = WORKSPACE_ROOT / "data" / "petfinder-ai-fur-good" / "sources" / "petfinder-tabular"
DATA_DIR = PROJECT_DATA_DIR if (PROJECT_DATA_DIR / "train.csv").exists() else WORKSPACE_DATA_DIR
LOOKUP_DIR = DATA_DIR if (DATA_DIR / "PetFinder-BreedLabels.csv").exists() else PROJECT_DIR / "lookups"
OUT_DIR = PROJECT_DIR / "models"
TARGET = "AdoptionSpeed"
NUMERIC = ["Age", "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "VideoAmt", "PhotoAmt"]
CATEGORICAL = ["Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "State"]
FEATURES = CATEGORICAL + NUMERIC


def load_lookups() -> dict[str, dict[str, str]]:
    breed_df = pd.read_csv(LOOKUP_DIR / "PetFinder-BreedLabels.csv")
    color_df = pd.read_csv(LOOKUP_DIR / "PetFinder-ColorLabels.csv")
    state_df = pd.read_csv(LOOKUP_DIR / "PetFinder-StateLabels.csv")
    return {
        "Type": {"1": "Dog", "2": "Cat"},
        "Gender": {"1": "Male", "2": "Female", "3": "Mixed"},
        "Breed1": dict(zip(breed_df.BreedID.astype(str), breed_df.BreedName.astype(str))),
        "Breed2": dict(zip(breed_df.BreedID.astype(str), breed_df.BreedName.astype(str))),
        "Color1": dict(zip(color_df.ColorID.astype(str), color_df.ColorName.astype(str))),
        "Color2": dict(zip(color_df.ColorID.astype(str), color_df.ColorName.astype(str))),
        "Color3": dict(zip(color_df.ColorID.astype(str), color_df.ColorName.astype(str))),
        "State": dict(zip(state_df.StateID.astype(str), state_df.StateName.astype(str))),
    }


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Map ID-coded categorical fields to readable categories used by the model."""
    data = frame.copy()
    lookups = load_lookups()
    for col in CATEGORICAL:
        data[col] = data[col].astype(str).map(lookups[col]).fillna("Unknown")
    for col in NUMERIC:
        data[col] = pd.to_numeric(data[col], errors="coerce").fillna(0)
    return data[FEATURES]


def make_model(iterations: int = 1000) -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=iterations,
        depth=7,
        learning_rate=0.045,
        loss_function="MultiClass",
        eval_metric="WKappa",
        l2_leaf_reg=5.0,
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(DATA_DIR / "train.csv")
    X = prepare_features(raw)
    y = raw[TARGET].astype(int).to_numpy()
    groups = raw["RescuerID"].astype(str).to_numpy()
    oof = np.zeros((len(raw), 5), dtype=np.float32)
    majority_oof = np.zeros(len(raw), dtype=np.int64)
    inner_selected_iterations: list[int] = []
    fold_rows: list[dict[str, int | float]] = []
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(X, y, groups), start=1):
        outer_train_x = X.iloc[train_idx]
        outer_train_y = y[train_idx]
        outer_train_groups = groups[train_idx]
        inner_splitter = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=42 + fold
        )
        inner_train_pos, inner_valid_pos = next(
            inner_splitter.split(outer_train_x, outer_train_y, outer_train_groups)
        )
        inner_train_idx = train_idx[inner_train_pos]
        inner_valid_idx = train_idx[inner_valid_pos]
        assert set(groups[inner_train_idx]).isdisjoint(groups[inner_valid_idx])
        assert set(groups[inner_train_idx]).isdisjoint(groups[valid_idx])
        assert set(groups[inner_valid_idx]).isdisjoint(groups[valid_idx])

        selection_model = make_model()
        selection_model.fit(
            X.iloc[inner_train_idx], y[inner_train_idx],
            cat_features=CATEGORICAL,
            eval_set=(X.iloc[inner_valid_idx], y[inner_valid_idx]),
            early_stopping_rounds=120,
            verbose=False,
        )
        best_index = selection_model.get_best_iteration()
        selected_trees = (int(best_index + 1) if best_index is not None and best_index >= 0
                          else int(selection_model.tree_count_))
        inner_selected_iterations.append(selected_trees)

        model = make_model(selected_trees)
        model.fit(X.iloc[train_idx], y[train_idx], cat_features=CATEGORICAL, verbose=False)
        oof[valid_idx] = model.predict_proba(X.iloc[valid_idx])
        majority_oof[valid_idx] = np.bincount(y[train_idx], minlength=5).argmax()
        fold_pred = oof[valid_idx].argmax(axis=1)
        outer_qwk = cohen_kappa_score(y[valid_idx], fold_pred, weights='quadratic')
        fold_rows.append({
            "fold": fold,
            "outer_validation_rows": int(len(valid_idx)),
            "inner_validation_rows": int(len(inner_valid_idx)),
            "inner_selected_iterations": selected_trees,
            "outer_qwk": float(outer_qwk),
        })
        print(f"fold={fold} n={len(valid_idx)} inner_selected_iter={selected_trees} outer_qwk={outer_qwk:.4f}")

    pred = oof.argmax(axis=1)
    longer_stay_target = (y >= 3).astype(int)
    longer_stay_score = oof[:, 3:].sum(axis=1)
    calibration_bins = pd.qcut(longer_stay_score, q=10, labels=False, duplicates="drop")
    calibration = (
        pd.DataFrame({"bin": calibration_bins, "score": longer_stay_score, "observed": longer_stay_target})
        .groupby("bin", observed=True)
        .agg(n=("observed", "size"), mean_score=("score", "mean"), observed_rate=("observed", "mean"))
        .reset_index(drop=True)
        .to_dict(orient="records")
    )
    metrics = {
        "dataset": "datuman/petfinder-adoption-tabular-only-tables (CC0-1.0)",
        "n_rows": int(len(raw)),
        "n_features": int(len(FEATURES)),
        "validation": ("Nested 3-fold StratifiedGroupKFold; outer RescuerID groups held out, "
                        "iterations selected on one inner group-stratified split per outer fold"),
        "iteration_selection": ("Within each outer training partition, CatBoost early stopping uses the first "
                                  "split of a shuffled 5-fold StratifiedGroupKFold (seed=42+outer fold); "
                                  "the model is then refit on the full outer training partition before scoring"),
        "target_counts": {str(int(k)): int(v) for k, v in pd.Series(y).value_counts().sort_index().items()},
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "quadratic_weighted_kappa": float(cohen_kappa_score(y, pred, weights="quadratic")),
        "ordinal_mae": float(mean_absolute_error(y, pred)),
        "majority_baseline": {
            "accuracy": float(accuracy_score(y, majority_oof)),
            "macro_f1": float(f1_score(y, majority_oof, average="macro")),
            "quadratic_weighted_kappa": float(cohen_kappa_score(y, majority_oof, weights="quadratic")),
            "ordinal_mae": float(mean_absolute_error(y, majority_oof)),
        },
        "longer_stay_ranking": {
            "positive_definition": "AdoptionSpeed >= 3: adopted in 31-90 days or not adopted after 100 days",
            "prevalence": float(longer_stay_target.mean()),
            "roc_auc": float(roc_auc_score(longer_stay_target, longer_stay_score)),
            "average_precision": float(average_precision_score(longer_stay_target, longer_stay_score)),
            "brier_score": float(brier_score_loss(longer_stay_target, longer_stay_score)),
            "calibration_deciles": calibration,
            "interpretation": "Historical ranking signal for human review; not an individual prognosis or donation prediction.",
        },
        "inner_selected_iterations": inner_selected_iterations,
        "folds": fold_rows,
        "classification_report": classification_report(y, pred, output_dict=True, zero_division=0),
        "interpretation_limit": "Historical Malaysian adoption speed is an urgency proxy, not donation propensity or causal impact.",
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    np.savez_compressed(OUT_DIR / "oof_predictions.npz", probabilities=oof, target=y)
    pd.DataFrame({"target": y, "prediction": pred, "longer_stay_score": longer_stay_score}).to_csv(OUT_DIR / "oof_predictions.csv", index=False)

    final_iterations = max(1, int(np.median(inner_selected_iterations)))
    final_model = make_model(final_iterations)
    final_model.fit(X, y, cat_features=CATEGORICAL, verbose=False)
    final_model.save_model(str(OUT_DIR / "adoption_speed.cbm"))
    (OUT_DIR / "model_metadata.json").write_text(json.dumps({"features": FEATURES, "categorical": CATEGORICAL, "numeric": NUMERIC, "iterations": final_iterations}, indent=2), encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ["accuracy", "macro_f1", "quadratic_weighted_kappa", "ordinal_mae", "inner_selected_iterations"]}, indent=2))
    print(f"saved model and metrics in {OUT_DIR}")


if __name__ == "__main__":
    main()
