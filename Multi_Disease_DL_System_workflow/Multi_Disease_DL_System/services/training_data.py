"""Re-creates each notebook's preprocessing (training split only).
Used for SHAP background data, input range checks and missing-value medians."""
from functools import lru_cache

import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split

from config.settings import DATA_DIR

SEED = 42
DIABETES_ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def _xy(slug):
    if slug == "breast_cancer":
        df = pd.read_csv(DATA_DIR / "data.csv").drop(columns=["Unnamed: 32"], errors="ignore")
        return df.drop(columns=["diagnosis", "id"]), df["diagnosis"].map({"B": 0, "M": 1})
    if slug == "diabetes":
        df = pd.read_csv(DATA_DIR / "diabetes.csv")
        for col in DIABETES_ZERO_AS_MISSING:
            df[col] = df[col].replace(0, df.loc[df[col] != 0, col].median())
        return df.drop(columns=["Outcome"]), df["Outcome"]
    if slug == "heart_disease":
        df = pd.read_csv(DATA_DIR / "heart.csv").drop_duplicates().reset_index(drop=True)
        return df.drop(columns=["target"]), df["target"]
    if slug == "kidney_disease":
        df = pd.read_csv(DATA_DIR / "new_model.csv")
        X = df.drop(columns=["Class"])
        return X.fillna(X.median()), df["Class"].astype(int)
    if slug == "lung_cancer":
        df = pd.read_csv(DATA_DIR / "survey lung cancer.csv")
        df.columns = df.columns.str.strip().str.replace(" ", "_")
        df["GENDER"] = df["GENDER"].map({"M": 1, "F": 0})
        return df.drop(columns=["LUNG_CANCER"]), df["LUNG_CANCER"].map({"YES": 1, "NO": 0})
    if slug == "stroke":
        df = pd.read_csv(DATA_DIR / "healthcare-dataset-stroke-data.csv").drop_duplicates().reset_index(drop=True)
        df["bmi"] = df["bmi"].fillna(df["bmi"].median())
        df = df.drop(columns=["id"])
        df["gender"] = df["gender"].map({"Female": 0, "Male": 1, "Other": 2})
        df = pd.get_dummies(df, columns=["ever_married", "work_type", "Residence_type", "smoking_status"], dtype=int)
        return df.drop(columns=["stroke"]), df["stroke"]
    if slug == "liver_hepatitis_c":
        df = pd.read_csv(DATA_DIR / "HepatitisCdata.csv", index_col=0)
        prefix = df["Category"].str.strip().str[0]
        y = prefix.map({"0": 2, "1": 3, "2": 1, "3": 0})   # Cirrhosis, Fibrosis, Healthy, Hepatitis
        df["Sex"] = df["Sex"].map({"m": 0, "f": 1})
        return df.drop(columns=["Category"]), y
    raise ValueError(f"Unknown disease: {slug}")


@lru_cache(maxsize=None)
def load_split(slug):
    """Returns (X_train, X_test, y_test) with the same split as the notebook."""
    X, y = _xy(slug)
    test_size = 0.30 if slug == "liver_hepatitis_c" else 0.20
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=SEED, stratify=y)
    if slug == "liver_hepatitis_c":
        _, X_test, _, y_test = train_test_split(X_test, y_test, test_size=0.50, random_state=SEED, stratify=y_test)
        imputer = KNNImputer(n_neighbors=5).fit(X_train)
        X_train = pd.DataFrame(imputer.transform(X_train), columns=X.columns, index=X_train.index)
        X_test = pd.DataFrame(imputer.transform(X_test), columns=X.columns, index=X_test.index)
    elif slug == "stroke":
        X_train, _ = train_test_split(X_train, test_size=0.15, random_state=SEED, stratify=y_train)
    return X_train, X_test, y_test
