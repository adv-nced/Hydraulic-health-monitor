"""
model_config.py
Defines the 4 target models: feature subsets, pipeline structure, and hyperparameters,
exactly as specified.
"""
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from simulator import COOLER_LABELS, VALVE_LABELS, PUMP_LABELS, ACCUM_LABELS

TARGETS = {
    "cooler": {
        "display_name": "Cooler Condition",
        "labels": COOLER_LABELS,
        "features": ["PS1_max", "PS2_range", "PS4_max", "TS1_std", "TS4_min", "TS4_q25"],
        "needs_preprocessing": True,  # imputer present in pipeline
        "build": lambda: Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("xgb", XGBClassifier(
                objective="multi:softprob", eval_metric="mlogloss", random_state=42, n_jobs=-1,
                subsample=1.0, n_estimators=500, min_child_weight=5, max_depth=6,
                learning_rate=0.05, colsample_bytree=0.8,
            )),
        ]),
        "model_step": "xgb",
    },
    "valve": {
        "display_name": "Valve Condition",
        "labels": VALVE_LABELS,
        "features": ["PS2_std", "PS2_mean"],
        "needs_preprocessing": True,
        "build": lambda: Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("rft", RandomForestClassifier(
                random_state=42, n_jobs=-1,
                n_estimators=100, min_samples_leaf=1, max_features="sqrt", max_depth=None,
            )),
        ]),
        "model_step": "rft",
    },
    "pump": {
        "display_name": "Pump Leakage",
        "labels": PUMP_LABELS,
        "reversed_severity": True,  # index 0 ("no leakage") is the HEALTHY state, unlike other targets
        "features": ["EPS1_mean", "EPS1_std", "EPS1_min", "EPS1_max", "EPS1_q25", "EPS1_q75",
                     "FS1_mean", "FS1_std", "FS1_q25", "FS1_q75", "FS2_std",
                     "PS1_min", "PS1_max", "PS1_median", "PS1_range", "PS1_q25",
                     "PS2_median", "PS2_q25", "PS3_mean", "PS3_std", "PS3_q25", "PS3_q75",
                     "PS4_min", "PS6_iqr", "TS1_std", "TS2_min", "TS2_max", "TS2_median", "TS2_q25",
                     "VS1_std", "VS1_min", "VS1_max", "VS1_range", "VS1_q75"],
        "needs_preprocessing": True,
        "build": lambda: Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("dtree", DecisionTreeClassifier(
                random_state=42, criterion="entropy", max_depth=5,
                max_features=None, min_samples_leaf=5,
            )),
        ]),
        "model_step": "dtree",
    },
    "accumulator": {
        "display_name": "Hydraulic Accumulator",
        "labels": ACCUM_LABELS,
        "features": ["PS3_std", "FS2_q25", "PS3_median", "FS2_range", "PS2_std", "TS1_mean",
                     "PS1_mean", "FS2_std", "TS4_iqr", "TS4_std", "TS2_std", "VS1_range",
                     "FS1_std", "PS4_mean", "PS1_std", "VS1_q75"],
        "needs_preprocessing": True,
        "build": lambda: Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("xgb", XGBClassifier(
                objective="multi:softprob", eval_metric="mlogloss", random_state=42, n_jobs=-1,
                subsample=0.8, n_estimators=500, min_child_weight=1, max_depth=4,
                learning_rate=0.2, colsample_bytree=0.7,
            )),
        ]),
        "model_step": "xgb",
    },
}
