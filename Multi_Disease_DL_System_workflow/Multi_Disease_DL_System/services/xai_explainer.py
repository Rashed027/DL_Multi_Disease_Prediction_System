"""Step 9: patient-specific SHAP attribution (global importance kept for the performance page)."""
import numpy as np
import pandas as pd
import shap

from config.feature_schema import ONE_HOT_FIELDS
from config.settings import ARTIFACT_DIR
from services.prediction_engine import predict_proba
from services.training_data import load_split


def shap_attribution(slug, x_scaled, model_data, class_index, background_size=50):
    """SHAP values for the probability of the predicted class."""
    columns = model_data["columns"]
    X_train = load_split(slug)[0][columns]
    background = X_train.sample(min(background_size, len(X_train)), random_state=42)
    background = np.asarray(model_data["scaler"].transform(background), dtype=np.float32)

    def probability(x):
        return predict_proba(x, model_data)[:, class_index]

    explainer = shap.PermutationExplainer(probability, background, seed=42)
    result = explainer(x_scaled, max_evals=max(500, 10 * (2 * len(columns) + 1)), silent=True)
    contributions = pd.Series(result.values[0], index=columns)

    # Add the one-hot columns of one field back together.
    for name in ONE_HOT_FIELDS.get(slug, []):
        group = [c for c in columns if c.startswith(name + "_")]
        total = contributions[group].sum()
        contributions = contributions.drop(group)
        contributions[name] = total

    order = contributions.abs().sort_values(ascending=False).index
    return contributions[order], float(result.base_values[0])


def load_global_feature_importance(slug, top_n=15):
    path = ARTIFACT_DIR / slug / "feature_importance.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    feature_col, score_col = df.columns[:2]
    df[score_col] = pd.to_numeric(df[score_col], errors="coerce")
    return df.dropna(subset=[score_col]).sort_values(score_col, ascending=False).head(top_n)
