"""Step 4: gradient boosting challenger. YOURS TO WRITE, after the baseline.

Run:  uv run python -m credit_default.challenger

Spec
----
1. Load train and val. Use data.split_xy(df) with no feature list: that gives
   every column except the target, dates and Lending Club's benchmark columns.
2. LightGBM handles nulls natively. Cast object columns to pandas "category"
   (same categories on train and val) instead of one-hot encoding.
3. Fit LGBMClassifier with early stopping on val (callbacks=[early_stopping(50)]).
4. Tune with Optuna, 30 to 50 trials: num_leaves, learning_rate,
   min_child_samples, feature_fraction, bagging_fraction, lambda_l2.
   Objective: val AUC.
5. Print metrics.evaluate on val, save to reports/challenger_val.json, and
   compare against reports/baseline_val.json.
6. Save the model to models/challenger.joblib.

Watch for
---------
- Tuning on val means val is no longer a clean estimate. That is what the
  test split is for. Still do not touch it here.
- If the top feature by importance is something you cannot explain as known
  at application time, stop and check config.LEAKAGE_COLS.

Expect 0.01 to 0.03 AUC over the baseline. A small gain is the normal result
on this data and is worth reporting honestly.
"""

from __future__ import annotations

import json

import joblib
import optuna
from lightgbm import (
    LGBMClassifier,
    early_stopping,
    log_evaluation,
)
from sklearn.metrics import roc_auc_score

from . import config as cfg
from . import data, metrics


def _categorical_columns(X_train, X_val):
    categorical = X_train.select_dtypes(
        include=["object", "string", "category"]
    ).columns
    for column in categorical:
        categories = X_train[column].dropna().unique().tolist()
        X_train[column] = X_train[column].astype("category").cat.set_categories(categories)
        X_val[column] = X_val[column].astype("category").cat.set_categories(categories)
    return categorical.tolist()


def main() -> None:
    train_df = data.load_split("train")
    val_df = data.load_split("val")
    X_train, y_train = data.split_xy(train_df)
    X_val, y_val = data.split_xy(val_df)
    X_train = X_train.drop(columns=["addr_state"])
    X_val = X_val.drop(columns=["addr_state"])

    categorical_features = _categorical_columns(X_train, X_val)
    fixed_params = {
        "objective": "binary",
        "n_estimators": 2000,
        "learning_rate": 0.03,
        "bagging_freq": 1,
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": -1,
    }

    def objective(trial: optuna.Trial) -> float:
        params = {
            **fixed_params,
            "num_leaves": trial.suggest_int("num_leaves", 15, 128),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 500),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 100.0, log=True),
        }
        model = LGBMClassifier(**params)
        model.fit(
            X_train,
            y_train,
            categorical_feature=categorical_features,
            eval_X=X_val,
            eval_y=y_val,
            callbacks=[early_stopping(50), log_evaluation(0)],
        )
        pd_val = model.predict_proba(X_val)[:, 1]
        return float(roc_auc_score(y_val, pd_val))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(objective, n_trials=40)

    best_params = {**fixed_params, **study.best_params}
    model = LGBMClassifier(**best_params)
    model.fit(
        X_train,
        y_train,
        categorical_feature=categorical_features,
        eval_X=X_val,
        eval_y=y_val,
        callbacks=[early_stopping(50), log_evaluation(0)],
    )
    pd_val = model.predict_proba(X_val)[:, 1]

    challenger_metrics = metrics.evaluate(y_val, pd_val)
    print("Best trial:", study.best_trial.number)
    print("Best parameters:", study.best_params)
    print(challenger_metrics)
    gain_importances = model.booster_.feature_importance(importance_type="gain")
    total_gain = gain_importances.sum()
    importances = sorted(
        zip(X_train.columns, gain_importances),
        key=lambda item: item[1],
        reverse=True,
    )
    print("Top feature importances by gain:")
    for name, importance in importances[:15]:
        share = importance / total_gain if total_gain else 0.0
        print(f"  {name}: gain={importance:.2f} ({share:.1%})")

    cfg.ROOT.joinpath("reports").mkdir(parents=True, exist_ok=True)
    with cfg.ROOT.joinpath("reports", "challenger_val.json").open("w") as file:
        json.dump(challenger_metrics, file, indent=2)

    baseline_path = cfg.ROOT / "reports" / "baseline_val.json"
    if baseline_path.exists():
        baseline_metrics = json.loads(baseline_path.read_text())
        print(
            "Validation AUC: "
            f"challenger={challenger_metrics['auc']:.6f}, "
            f"baseline={baseline_metrics['auc']:.6f}"
        )

    cfg.ROOT.joinpath("models").mkdir(parents=True, exist_ok=True)
    joblib.dump(model, cfg.ROOT / "models" / "challenger.joblib")


if __name__ == "__main__":
    main()
