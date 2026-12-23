import pandas as pd
import requests
import streamlit as st

from config.disease_config import DISEASE_CONFIG
from config.feature_schema import SCHEMA, DATA_NOTES
from config.settings import APP_TITLE, OLLAMA_MODEL
from services.feature_processor import validate_and_align, scale
from services.llm_explainer import explain_result
from services.llm_router import route_symptoms
from services.model_loader import load_disease_model
from services.prediction_engine import predict
from services.xai_explainer import shap_attribution, load_global_feature_importance

st.set_page_config(page_title=APP_TITLE, page_icon="🧬", layout="wide")
st.title("🧬 AI Multi-Disease Prediction System")
st.warning("Research prototype, not a medical device or diagnosis. For chest pain, breathing difficulty, "
           "sudden weakness, face drooping or speech trouble, seek emergency care immediately.")


@st.cache_resource
def cached_model(slug):
    return load_disease_model(slug, device="cpu")


def prediction_page():
    state = st.session_state

    # 1-3: symptom text -> LLM analysis -> shortlist
    st.header("1. Describe your symptoms")
    symptoms = st.text_area("Symptoms", placeholder="e.g. frequent urination, constant thirst, tiredness")
    if st.button("Analyse symptoms", type="primary"):
        state.pop("result", None)
        state.pop("route", None)
        if not symptoms.strip():
            st.error("Please describe at least one symptom.")
        else:
            try:
                with st.spinner(f"{OLLAMA_MODEL} is analysing..."):
                    shortlist, note = route_symptoms(symptoms)
                state["route"] = {"shortlist": shortlist, "note": note}
            except (requests.RequestException, ValueError, KeyError, AttributeError) as exc:
                state["route"] = {"shortlist": [], "note": ""}
                st.error(f"LLM analysis unavailable ({exc}). Choose a disease manually below.")

    route = state.get("route")
    if route is None:
        return

    # 4: the user selects the disease
    st.header("2. Select a disease")
    shortlist = route["shortlist"]
    if route["note"]:
        st.info(route["note"])
    manual = True
    if shortlist:
        manual = st.checkbox("Choose from all seven diseases instead")
    else:
        st.caption("No shortlist was produced, so all diseases are shown.")
    disease = st.radio("Disease", list(DISEASE_CONFIG) if manual else shortlist, index=None)
    if disease is None:
        return
    slug = DISEASE_CONFIG[disease]

    try:
        model_data = cached_model(slug)
    except Exception as exc:
        st.error(f"Could not load {disease}: {exc}")
        return

    # 5: disease-specific clinical form
    st.header("3. Clinical features")
    if slug in DATA_NOTES:
        st.error(DATA_NOTES[slug])
    with st.form(f"form_{slug}"):
        raw = {}
        cols = st.columns(3)
        for i, field in enumerate(SCHEMA[slug]):
            key = f"{slug}_{field['name']}"
            with cols[i % 3]:
                if field["kind"] == "choice":
                    raw[field["name"]] = st.selectbox(field["label"], list(field["options"]), index=None, key=key)
                else:
                    integer = field["integer"]
                    raw[field["name"]] = st.number_input(
                        field["label"] + (" (optional)" if field["optional"] else ""), value=None,
                        step=int(field["step"]) if integer else float(field["step"]),
                        format="%d" if integer else "%.4f", key=key)
        submitted = st.form_submit_button("Run prediction", type="primary")

    if submitted:
        state.pop("result", None)
        try:
            # 6: validation and column alignment
            frame, warnings = validate_and_align(slug, raw, model_data["columns"])
            # 7: saved scaler
            x = scale(frame, model_data)
            # 8: model prediction
            result = predict(x, model_data)
        except Exception as exc:
            st.error(f"Prediction failed:\n\n{exc}")
            return

        # 9: SHAP, 10: LLM explanation
        contributions, explanation = None, None
        try:
            with st.spinner("Calculating SHAP attribution..."):
                contributions, _ = shap_attribution(slug, x, model_data, result["prediction_index"])
        except Exception as exc:
            st.error(f"SHAP attribution failed: {exc}")
        if contributions is not None:
            inputs = {**frame.iloc[0].to_dict(), **{k: v for k, v in raw.items() if v is not None}}
            try:
                with st.spinner("Writing explanation..."):
                    explanation = explain_result(disease, result, contributions, inputs)
            except (requests.RequestException, ValueError, KeyError) as exc:
                st.info(f"LLM explanation unavailable ({exc}). The prediction and SHAP values are unaffected.")
        state["result"] = {"slug": slug, "output": result, "warnings": warnings,
                           "shap": contributions, "explanation": explanation}

    # 11: final result
    saved = state.get("result")
    if not saved or saved["slug"] != slug:
        return
    result = saved["output"]
    st.header("4. Result")
    for warning in saved["warnings"]:
        st.warning(warning)
    st.metric("Model prediction", result["prediction"])
    probs = pd.DataFrame({"Class": result["classes"], "Probability": result["probabilities"]})
    st.bar_chart(probs.set_index("Class"))
    if len(result["classes"]) == 2:
        st.caption(f"Decision threshold: {result['threshold']:.3f}")
    if saved["shap"] is not None:
        st.subheader("SHAP attribution for this input")
        st.caption(f"Positive values pushed towards '{result['prediction']}', negative values away from it.")
        st.bar_chart(saved["shap"].head(10).rename("SHAP value"), horizontal=True)
    if saved["explanation"]:
        st.subheader("LLM explanation")
        st.write(saved["explanation"])


def performance_page():
    st.header("Saved test-set performance")
    disease = st.selectbox("Disease", list(DISEASE_CONFIG))
    slug = DISEASE_CONFIG[disease]
    info = cached_model(slug)["info"]
    st.subheader(info.get("best_model", ""))
    cols = st.columns(3)
    for i, (name, value) in enumerate(info.get("test_metrics", {}).items()):
        cols[i % 3].metric(name, f"{float(value):.4f}")
    if slug in DATA_NOTES:
        st.error(DATA_NOTES[slug])
    importance = load_global_feature_importance(slug)
    if importance is not None:
        st.subheader("Global feature importance")
        st.bar_chart(importance.set_index(importance.columns[0])[importance.columns[1]])


page = st.sidebar.radio("Navigation", ["Disease Prediction", "Model Performance"])
prediction_page() if page == "Disease Prediction" else performance_page()
