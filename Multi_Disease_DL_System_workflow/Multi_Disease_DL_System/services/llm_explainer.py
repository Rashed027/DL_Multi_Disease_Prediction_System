"""Step 10: the LLM explains the output; it cannot change the prediction."""
import requests

from config.settings import OLLAMA_URL, OLLAMA_MODEL


def explain_result(disease, result, contributions, inputs, timeout=120):
    probs = {str(c): round(float(p), 4) for c, p in zip(result["classes"], result["probabilities"])}
    factors = "\n".join(
        f"- {name} = {inputs.get(name, 'n/a')}: {'raised' if value > 0 else 'lowered'} "
        f"the model probability of '{result['prediction']}' by {abs(value):.3f}"
        for name, value in contributions.head(5).items())
    prompt = (
        "Explain this research-model output in plain, cautious language, in under 150 words. "
        "Do not change the predicted class or probabilities, do not diagnose, do not add medical facts "
        "about the patient, and advise clinical assessment. SHAP values describe model behaviour, not causes.\n"
        f"Disease category: {disease}\nPrediction: {result['prediction']}\n"
        f"Class probabilities: {probs}\nMain SHAP factors:\n{factors}"
    )
    response = requests.post(OLLAMA_URL, timeout=timeout, json={
        "model": OLLAMA_MODEL, "stream": False, "messages": [{"role": "user", "content": prompt}]})
    response.raise_for_status()
    return response.json()["message"]["content"]
