import json
import joblib
import torch
from pathlib import Path
from models.dl_architectures import ARCH
from config.settings import ARTIFACT_DIR

def load_disease_model(slug, device="cpu"):
    folder = Path(ARTIFACT_DIR) / slug
    required = ["best_model.pt", "scaler.pkl", "columns.pkl", "model_info.json"]
    missing = [name for name in required if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{slug}: missing artifact(s): {', '.join(missing)}")
    # Checkpoints in the supplied notebooks contain weights only; rebuild the exact architecture.
    try:
        ckpt = torch.load(folder / "best_model.pt", map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(folder / "best_model.pt", map_location=device)
    name = ckpt["name"]
    if name not in ARCH:
        raise ValueError(f"Unsupported architecture in checkpoint: {name}")
    model = ARCH[name](int(ckpt["n_features"]), int(ckpt["n_classes"]))
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device).eval()
    scaler = joblib.load(folder / "scaler.pkl")
    columns = joblib.load(folder / "columns.pkl")
    imputer_path = folder / "imputer.pkl"
    imputer = joblib.load(imputer_path) if imputer_path.exists() else None
    with open(folder / "model_info.json", encoding="utf-8") as f:
        info = json.load(f)
    if len(columns) != int(ckpt["n_features"]):
        raise ValueError(f"Feature count mismatch for {slug}: columns={len(columns)}, model={ckpt['n_features']}")
    return {"model": model, "scaler": scaler, "columns": list(columns), "imputer": imputer,
            "info": info, "model_name": name, "n_features": int(ckpt["n_features"]),
            "n_classes": int(ckpt["n_classes"]), "device": device}
