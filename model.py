"""
model.py — THE ONLY FILE YOU EDIT. Everything is fair game: missing value
handling, outlier handling, encoding categorical columns, scaling, feature
engineering, and choice of model (linear regression, random forest,
gradient boosting, SVR, anything from scikit-learn).

Must define:
  train_and_predict(train_df, test_features_df) -> array-like of predictions

train_df includes the target column (see config.py for its name).
test_features_df does NOT include the target -- that's the whole point.
Fit everything (scalers, encoders, the model itself) using ONLY train_df.
Never read data/test_target_LOCKED.csv from anywhere.

Run directly with:  python model.py
This is the ONLY command you run per experiment. It trains, predicts,
scores, and prints a results block -- nothing else happens automatically.
There is NO keep/revert logic in this file. That decision is yours to
make by hand, using git, after reading the printed score. See program.md.
"""

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder

import prepare
from config import TARGET_COLUMN


def train_and_predict(train_df: pd.DataFrame, test_features_df: pd.DataFrame):
    target = train_df[TARGET_COLUMN]
    features = train_df.drop(columns=[TARGET_COLUMN])

    categorical_cols = features.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = features.select_dtypes(exclude=["object"]).columns.tolist()

    # Feature engineering - same as exp7 (best)
    for df in [features, test_features_df]:
        if "bmi" in df.columns and "smoker" in df.columns:
            smoker_ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            smoker_ohe.fit(train_df[["smoker"]])
            smoker_names = smoker_ohe.get_feature_names_out(["smoker"])
            smoker_idx = list(smoker_names).index("smoker_yes")

            sm = smoker_ohe.transform(df[["smoker"]])[:, smoker_idx]
            df["bmi_x_smoker"] = df["bmi"].values * sm
            df["bmi_x_children"] = df["bmi"].values * df["children"].values

        if "age" in df.columns and "bmi" in df.columns:
            df["age_x_bmi"] = df["age"].values * df["bmi"].values

    numeric_cols = features.select_dtypes(exclude=["object"]).columns.tolist()

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    ohe.fit(features[categorical_cols])

    X_train_ohe = ohe.transform(features[categorical_cols])
    X_test_ohe = ohe.transform(test_features_df[categorical_cols])

    X_train = pd.concat([
        features[numeric_cols].reset_index(drop=True),
        pd.DataFrame(X_train_ohe, columns=ohe.get_feature_names_out(categorical_cols))
    ], axis=1)

    X_test = pd.concat([
        test_features_df[numeric_cols].reset_index(drop=True),
        pd.DataFrame(X_test_ohe, columns=ohe.get_feature_names_out(categorical_cols))
    ], axis=1)

    model = GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.08,
        max_depth=3,
        subsample=0.9,
        min_samples_split=5,
        random_state=42
    )
    model.fit(X_train, target)
    return model.predict(X_test)


if __name__ == "__main__":
    t0 = time.perf_counter()
    result = prepare.evaluate(train_and_predict)
    runtime_seconds = round(time.perf_counter() - t0, 2)

    print("---")
    print(f"r2:               {result['r2']:.4f}")
    print(f"runtime_seconds:  {runtime_seconds}")
    print("---")
