"""Step 3: logistic regression baseline. YOURS TO WRITE.

Run:  uv run python -m credit_default.baseline

Spec
----
1. Load train and val with data.load_split. Get X, y with
   data.split_xy(df, cfg.BASELINE_FEATURES).
2. Build one sklearn Pipeline so nothing is fitted on validation data:
     numeric:      SimpleImputer(strategy="median", add_indicator=True) -> StandardScaler
     categorical:  SimpleImputer(strategy="most_frequent") -> OneHotEncoder(handle_unknown="ignore")
     model:        LogisticRegression(max_iter=1000)
   Use ColumnTransformer to route columns by dtype.
3. Fit on train only. Predict PD on val with predict_proba(X)[:, 1].
4. Print metrics.evaluate(y_val, pd_val) and save it to reports/baseline_val.json.
5. Benchmark: score val using Lending Club's sub_grade alone (ordinal encode
   A1..G5 as 0..34, use it as the score). Report its AUC and KS next to yours.
   The model has to beat this to be worth anything.
6. Save the fitted pipeline to models/baseline.joblib.

Things to decide and be able to defend
--------------------------------------
- annual_inc is heavily right-skewed. Log transform or clip?
- Class imbalance: class_weight="balanced" helps ranking metrics a little but
  wrecks calibration. Which matters for a PD model?
- Do NOT touch the test split in this file. It is used once, at the end.

Expect val AUC around 0.66 to 0.70. Much higher means something leaked.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config as cfg
from . import data, metrics


def main() -> None:
    train_df = data.load_split("train")
    val_df = data.load_split("val")
    X_train, y_train = data.split_xy(train_df, cfg.BASELINE_FEATURES)
    X_val, y_val = data.split_xy(val_df, cfg.BASELINE_FEATURES)

    numeric_features = X_train.select_dtypes(include="number").columns.tolist()
    categorical_features = [
        column for column in X_train.columns if column not in numeric_features
    ]
    log_features = [
        "annual_inc",
        "revol_bal",
        "tot_coll_amt",
        "tot_cur_bal",
        "total_rev_hi_lim",
        "total_bal_ex_mort",
    ]
    log_features = [column for column in log_features if column in X_train.columns]
    numeric_features = [
        column for column in numeric_features if column not in log_features
    ]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    # annual_inc is heavily right-skewed ($7.5M outlier versus $60k median).
    # Log1p is monotonic, so it preserves the ranking of incomes while shrinking
    # the spacing between extreme values. This is the defensible choice for
    # right-skewed income and reduces outlier influence. The same treatment is
    # applied to balance and credit-limit columns, which have similar skew.
    log_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            (
                "log1p",
                FunctionTransformer(
                    np.log1p,
                    validate=False,
                    feature_names_out="one-to-one",
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("log", log_pipeline, log_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )

    pipeline.fit(X_train, y_train)
    pd_val = pipeline.predict_proba(X_val)[:, 1]

    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    coefficients = pipeline.named_steps["model"].coef_[0]
    print("Fitted coefficients:")
    for name, coefficient in sorted(
        zip(feature_names, coefficients),
        key=lambda item: abs(item[1]),
        reverse=True,
    ):
        print(f"  {name}: {coefficient:+.6f}")

    baseline_metrics = metrics.evaluate(y_val, pd_val)
    print(baseline_metrics)

    cfg.ROOT.joinpath("reports").mkdir(parents=True, exist_ok=True)
    with cfg.ROOT.joinpath("reports", "baseline_val.json").open("w") as file:
        json.dump(baseline_metrics, file, indent=2)

    sub_grade = val_df["sub_grade"].astype("string")
    sub_grade_score = sub_grade.str.extract(r"([A-G])([1-5])", expand=True)
    sub_grade_score = (
        sub_grade_score[0].map(
            {letter: index * 5 for index, letter in enumerate("ABCDEFG")}
        )
        + sub_grade_score[1].astype("float") - 1
    )
    benchmark_metrics = {
        "n": len(y_val),
        "auc": metrics.auc(
            y_val,
            sub_grade_score,
        ),
        "ks": metrics.ks(
            y_val,
            sub_grade_score,
        ),
    }
    print(
        "Sub-grade benchmark:",
        json.dumps(benchmark_metrics, indent=2),
    )
    with cfg.ROOT.joinpath("reports", "benchmark_val.json").open("w") as file:
        json.dump(benchmark_metrics, file, indent=2)

    cfg.ROOT.joinpath("models").mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, cfg.ROOT / "models" / "baseline.joblib")



if __name__ == "__main__":
    main()
