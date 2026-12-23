"""Disease-specific clinical form. Option codes match the training notebooks."""


def num(name, label, step=0.1, optional=False, integer=False):
    return {"name": name, "label": label, "kind": "number", "step": step,
            "optional": optional, "integer": integer}


def cat(name, label, options):
    return {"name": name, "label": label, "kind": "choice", "options": options}


YES_NO = {"No": 0, "Yes": 1}
LUNG_YES_NO = {"No": 1, "Yes": 2}   # survey dataset encoding

_BC_BASE = [("radius", "Radius"), ("texture", "Texture"), ("perimeter", "Perimeter"), ("area", "Area"),
            ("smoothness", "Smoothness"), ("compactness", "Compactness"), ("concavity", "Concavity"),
            ("concave points", "Concave points"), ("symmetry", "Symmetry"),
            ("fractal_dimension", "Fractal dimension")]
_BC = [num(f"{base}_{suffix}", f"{label} ({group})", step=0.001)
       for suffix, group in [("mean", "mean"), ("se", "standard error"), ("worst", "worst")]
       for base, label in _BC_BASE]

SCHEMA = {
    "breast_cancer": _BC,
    "diabetes": [
        num("Pregnancies", "Number of pregnancies", 1, integer=True),
        num("Glucose", "Plasma glucose, 2-hour OGTT (mg/dL)", 1.0, optional=True),
        num("BloodPressure", "Diastolic blood pressure (mm Hg)", 1.0, optional=True),
        num("SkinThickness", "Triceps skinfold thickness (mm)", 1.0, optional=True),
        num("Insulin", "2-hour serum insulin (µU/mL)", 1.0, optional=True),
        num("BMI", "Body mass index (kg/m²)", optional=True),
        num("DiabetesPedigreeFunction", "Diabetes pedigree function", 0.001),
        num("Age", "Age (years)", 1, integer=True),
    ],
    "heart_disease": [
        num("age", "Age (years)", 1, integer=True),
        cat("sex", "Sex", {"Female": 0, "Male": 1}),
        cat("cp", "Chest pain type (dataset code)", {f"Code {i}": i for i in range(4)}),
        num("trestbps", "Resting blood pressure (mm Hg)", 1.0),
        num("chol", "Serum cholesterol (mg/dL)", 1.0),
        cat("fbs", "Fasting blood sugar above 120 mg/dL", YES_NO),
        cat("restecg", "Resting ECG result (dataset code)", {f"Code {i}": i for i in range(3)}),
        num("thalach", "Maximum heart rate achieved", 1.0),
        cat("exang", "Exercise-induced angina", YES_NO),
        num("oldpeak", "ST depression (oldpeak)"),
        cat("slope", "ST segment slope (dataset code)", {f"Code {i}": i for i in range(3)}),
        cat("ca", "Major vessels seen on fluoroscopy", {str(i): i for i in range(5)}),
        cat("thal", "Thalassemia test (dataset code)", {f"Code {i}": i for i in range(4)}),
    ],
    "kidney_disease": [
        num("Bp", "Blood pressure (mm Hg)", 1.0),
        num("Sg", "Urine specific gravity", 0.005),
        cat("Al", "Urine albumin grade", {str(i): i for i in range(6)}),
        cat("Su", "Urine sugar grade", {str(i): i for i in range(6)}),
        cat("Rbc", "Urine red blood cells", {"Normal": 1, "Abnormal": 0}),
        num("Bu", "Blood urea (mg/dL)", 1.0),
        num("Sc", "Serum creatinine (mg/dL)"),
        num("Sod", "Sodium (mEq/L)"),
        num("Pot", "Potassium (mEq/L)"),
        num("Hemo", "Haemoglobin (g/dL)"),
        num("Wbcc", "White blood cell count (cells/µL)", 100.0),
        num("Rbcc", "Red blood cell count (million/µL)"),
        cat("Htn", "Hypertension", YES_NO),
    ],
    "lung_cancer": [
        cat("GENDER", "Sex", {"Female": 0, "Male": 1}),
        num("AGE", "Age (years)", 1, integer=True),
        *[cat(name, name.replace("_", " ").capitalize(), LUNG_YES_NO) for name in [
            "SMOKING", "YELLOW_FINGERS", "ANXIETY", "PEER_PRESSURE", "CHRONIC_DISEASE", "FATIGUE",
            "ALLERGY", "WHEEZING", "ALCOHOL_CONSUMING", "COUGHING", "SHORTNESS_OF_BREATH",
            "SWALLOWING_DIFFICULTY", "CHEST_PAIN"]],
    ],
    "stroke": [
        cat("gender", "Gender", {"Female": 0, "Male": 1, "Other": 2}),
        num("age", "Age (years)", 1.0),
        cat("hypertension", "Hypertension", YES_NO),
        cat("heart_disease", "Existing heart disease", YES_NO),
        cat("ever_married", "Ever married", {"No": "No", "Yes": "Yes"}),
        cat("work_type", "Work type", {"Private": "Private", "Self-employed": "Self-employed",
                                       "Government job": "Govt_job", "Child": "children",
                                       "Never worked": "Never_worked"}),
        cat("Residence_type", "Residence type", {"Urban": "Urban", "Rural": "Rural"}),
        num("avg_glucose_level", "Average glucose level (mg/dL)"),
        num("bmi", "Body mass index (kg/m²)", optional=True),
        cat("smoking_status", "Smoking status", {"Never smoked": "never smoked",
                                                 "Formerly smoked": "formerly smoked",
                                                 "Smokes": "smokes", "Unknown": "Unknown"}),
    ],
    "liver_hepatitis_c": [
        num("Age", "Age (years)", 1, integer=True),
        cat("Sex", "Sex", {"Male": 0, "Female": 1}),
        num("ALB", "Albumin (g/L)"), num("ALP", "Alkaline phosphatase (U/L)"),
        num("ALT", "ALT (U/L)"), num("AST", "AST (U/L)"),
        num("BIL", "Bilirubin (µmol/L)"), num("CHE", "Cholinesterase (kU/L)"),
        num("CHOL", "Cholesterol (mmol/L)"), num("CREA", "Creatinine (µmol/L)"),
        num("GGT", "GGT (U/L)"), num("PROT", "Total protein (g/L)"),
    ],
}

ONE_HOT_FIELDS = {"stroke": ["ever_married", "work_type", "Residence_type", "smoking_status"]}

DATA_NOTES = {
    "heart_disease": "Label check needed: in the supplied heart.csv, rows with target=1 have less exercise angina, "
                     "lower ST depression and fewer blocked vessels than target=0. The labels 'Disease' / "
                     "'No Disease' are therefore probably reversed. Do not rely on this result until the "
                     "dataset is verified and the model retrained.",
}
