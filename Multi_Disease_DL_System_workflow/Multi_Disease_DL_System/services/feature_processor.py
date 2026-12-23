"""Step 6 (validation and column alignment) and step 7 (saved scaler)."""
import numpy as np
import pandas as pd

from config.feature_schema import SCHEMA, ONE_HOT_FIELDS
from services.training_data import load_split, DIABETES_ZERO_AS_MISSING


def validate_and_align(slug, raw, columns):
    """raw = {field: value from the form}. Returns (one-row DataFrame, warnings)."""
    X_train = load_split(slug)[0]
    values, errors, warnings = {}, [], []
    for field in SCHEMA[slug]:
        name, label, value = field["name"], field["label"], raw.get(field["name"])
        if slug == "diabetes" and name in DIABETES_ZERO_AS_MISSING and value == 0:
            value = None
        if value is None:
            if field.get("optional"):
                value = float(X_train[name].median())
                warnings.append(f"{label}: not given, training median {value:g} used.")
            else:
                errors.append(f"{label} is required.")
                continue
        elif field["kind"] == "choice":
            if value not in field["options"]:
                errors.append(f"{label}: invalid option.")
                continue
            value = field["options"][value]
        else:
            value = float(value)
            if not np.isfinite(value) or value < 0:
                errors.append(f"{label} must be a non-negative number.")
                continue
            low, high = X_train[name].min(), X_train[name].max()
            if not low <= value <= high:
                warnings.append(f"{label}: {value:g} is outside the training range ({low:g} to {high:g}).")
        values[name] = value
    if errors:
        raise ValueError("\n".join(errors))

    for name in ONE_HOT_FIELDS.get(slug, []):
        chosen = f"{name}_{values.pop(name)}"
        for column in columns:
            if column.startswith(name + "_"):
                values[column] = int(column == chosen)

    missing = [c for c in columns if c not in values]
    if missing:
        raise ValueError("Columns missing after alignment: " + ", ".join(missing))
    return pd.DataFrame([[values[c] for c in columns]], columns=columns).astype(float), warnings


def scale(frame, model_data):
    if model_data.get("imputer") is not None:
        frame = pd.DataFrame(model_data["imputer"].transform(frame), columns=frame.columns)
    return np.asarray(model_data["scaler"].transform(frame), dtype=np.float32)
