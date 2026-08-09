"""
explain.py
Given a fitted pipeline + input features, produces:
  - the predicted class + probabilities
  - SHAP-based ranking of most influential SENSORS (aggregated across their features)
  - SHAP-based ranking of most influential FEATURES with a plain-language explanation
    of what that statistic means physically (e.g. high std = unstable/fluctuating reading)
"""
import numpy as np
import shap

STAT_MEANING = {
    "mean": "an unusual average level",
    "std": "unexpected fluctuation / instability",
    "min": "an abnormal minimum (dip) during the cycle",
    "max": "an abnormal spike (peak) during the cycle",
    "median": "an unusual typical (median) level",
    "range": "an unusually wide spread between highest and lowest readings",
    "q25": "an unusual lower-range (25th percentile) reading",
    "q75": "an unusual upper-range (75th percentile) reading",
    "iqr": "unusually high variability in the middle of the reading distribution",
}


def split_feature(feature_name):
    """'PS1_max' -> ('PS1', 'max')"""
    for stat in sorted(STAT_MEANING.keys(), key=len, reverse=True):
        suffix = "_" + stat
        if feature_name.endswith(suffix):
            return feature_name[: -len(suffix)], stat
    return feature_name, ""


def explain_prediction(pipeline, feature_names, X_row_df, top_n_sensors=4, top_n_features=5):
    """
    pipeline: fitted sklearn Pipeline with 'imputer' step + final estimator
    feature_names: list of feature column names (order matches X_row_df columns)
    X_row_df: single-row DataFrame with those columns
    """
    imputer = pipeline.named_steps.get("imputer")
    model = pipeline.steps[-1][1]

    X_raw = X_row_df[feature_names]
    X_proc = imputer.transform(X_raw) if imputer is not None else X_raw.values

    pred_class = int(pipeline.predict(X_raw)[0])
    proba = pipeline.predict_proba(X_raw)[0]

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_proc)
    sv = np.array(sv)

    # normalize shap array shape to 1D vector of per-feature contribution to predicted class
    if sv.ndim == 3:
        # (n_samples, n_features, n_classes)
        contrib = sv[0, :, pred_class]
    elif sv.ndim == 2 and sv.shape[0] == len(feature_names):
        # (n_features, n_classes) rare fallback
        contrib = sv[:, pred_class]
    elif isinstance(explainer.shap_values(X_proc), list):
        contrib = np.array(explainer.shap_values(X_proc)[pred_class])[0]
    else:
        contrib = sv[0]

    contrib = np.asarray(contrib).flatten()

    # ---- sensor-level aggregation ----
    sensor_scores = {}
    for fname, val in zip(feature_names, contrib):
        sensor, _ = split_feature(fname)
        sensor_scores[sensor] = sensor_scores.get(sensor, 0.0) + abs(float(val))
    top_sensors = sorted(sensor_scores.items(), key=lambda x: x[1], reverse=True)[:top_n_sensors]

    # ---- feature-level ranking + human explanation ----
    feat_ranked = sorted(zip(feature_names, contrib), key=lambda x: abs(x[1]), reverse=True)[:top_n_features]
    feature_explanations = []
    for fname, val in feat_ranked:
        sensor, stat = split_feature(fname)
        meaning = STAT_MEANING.get(stat, "an unusual reading pattern")
        direction = "pushing toward this prediction" if val > 0 else "pushing away from this prediction"
        feature_explanations.append({
            "feature": fname,
            "sensor": sensor,
            "stat": stat,
            "shap_value": float(val),
            "text": f"{sensor} shows {meaning} ({stat}), {direction}.",
        })

    return {
        "pred_class": pred_class,
        "proba": proba,
        "top_sensors": top_sensors,
        "feature_explanations": feature_explanations,
    }
