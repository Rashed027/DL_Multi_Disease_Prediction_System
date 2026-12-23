# Multi-Disease DL System

Streamlit research prototype using the seven disease artifact folders and the seven DL6 notebooks supplied in the ZIP.

## Setup (Windows PowerShell)

```powershell
cd D:\Multi_Disease_DL_System
pip install uv
uv venv .venv --python 3.11
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

## Artifact expectations

Each `artifacts/<disease>/` directory must contain `best_model.pt`, `scaler.pkl`, `columns.pkl`, and `model_info.json`. The application reconstructs the architecture named in the checkpoint using the exact six architecture definitions extracted from the supplied DL6 notebook. `imputer.pkl` is loaded only if present.

## Workflow

Symptom text -> Ollama shortlist (max 2) -> user selection -> disease form -> validation and column alignment -> saved scaler -> model -> SHAP -> LLM explanation -> result.

Run `ollama pull llama3.2:3b` once. If Ollama is not running, the disease can be chosen manually and the prediction and SHAP still work. SHAP needs the CSV files in `data/`.

Heart disease: the target labels in `data/heart.csv` appear reversed; verify the dataset before using that model.

## Safety

Research/educational use only. Not a medical device or diagnosis.
