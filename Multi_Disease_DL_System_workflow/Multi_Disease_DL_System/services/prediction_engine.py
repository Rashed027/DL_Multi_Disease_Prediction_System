"""Step 8: disease-specific model prediction."""
import numpy as np
import torch
import torch.nn.functional as F


def predict_proba(x, model_data):
    tensor = torch.as_tensor(np.asarray(x, dtype=np.float32), device=model_data.get("device", "cpu"))
    model = model_data["model"]
    model.eval()
    with torch.no_grad():
        return F.softmax(model(tensor), dim=1).cpu().numpy()


def predict(features, model_data):
    probs = predict_proba(features, model_data)[0]
    info = model_data["info"]
    classes = info["classes"]
    if len(classes) != len(probs):
        raise ValueError("Class labels and model output dimensions do not match.")
    threshold = float(info.get("threshold", 0.5))
    index = int(probs[1] >= threshold) if len(probs) == 2 else int(np.argmax(probs))
    return {"prediction": classes[index], "prediction_index": index,
            "classes": classes, "probabilities": probs, "threshold": threshold}
