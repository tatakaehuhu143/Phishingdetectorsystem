
import streamlit as st
import pandas as pd
import joblib
import base64
from pathlib import Path

from feature_extraction_30 import extract_features_30, FEATURE_NAMES


st.set_page_config(
    page_title="CatchAPhish - A Phishing Website Checker",
    page_icon="phishinglogo.png",
    layout="wide"
)


def get_base64_image(image_path: str):
    path = Path(image_path)
    if not path.exists():
        return None
    return base64.b64encode(path.read_bytes()).decode("utf-8")


logo_b64 = get_base64_image("phishinglogo.png")
logo_html = (
    f'<img src="data:image/png;base64,{logo_b64}" alt="CatchAPhish Logo" class="header-logo" />'
    if logo_b64
    else ""
)


# ---------- CUSTOM CSS ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Main background */
.stApp {
    background-color: #f7f9fc;
}

/* Remove top padding */
.block-container {
    max-width: 1200px;
    padding-top: 0rem !important;
    padding-bottom: 2rem;
}

/* Hide Streamlit header */
[data-testid="stHeader"] {
    display: none !important;
}

/* Hide Deploy button */
[data-testid="stAppDeployButton"] {
    display: none !important;
}

/* Hide three-dot menu and toolbar */
[data-testid="stToolbar"] {
    display: none !important;
}

#MainMenu {
    display: none !important;
}

/* Header */
.header-box {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    margin-bottom: 10px;
}

.header-logo {
    width: 110px;
    height: auto;
    margin-bottom: 10px;
}

.main-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: #17365d;
    font-size: 32px;
    font-weight: 800;
    text-align: center;
    margin-bottom: 4px;
    line-height: 1.2;
}

.sub-heading {
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: #17365d;
    font-size: 20px;
    font-weight: 700;
    text-align: center;
    margin-bottom: 8px;
}

.subtitle {
    color: #64748b;
    text-align: center;
    font-size: 15px;
    margin-bottom: 6px;
}

/* Headings */
h1, h2, h3 {
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: #17365d;
}

/* Buttons */
.stButton > button {
    background-color: #2457a6;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #173f7a;
    color: white;
}

/* Text input */
.stTextInput input {
    border-radius: 8px;
    border: 1px solid #cbd5e1;
}

/* Footer */
.footer {
    text-align: center;
    color: #94a3b8;
    font-size: 12px;
    padding-top: 25px;
}
</style>
""", unsafe_allow_html=True)


# ---------- LOAD MODELS ----------
@st.cache_resource
def load_models():
    rf_bundle = joblib.load("random_forest_30_model.pkl")
    dt_bundle = joblib.load("decision_tree_30_model.pkl")

    required_keys = [
        "model",
        "feature_names",
        "fill_values",
        "unavailable_features"
    ]

    for bundle in [rf_bundle, dt_bundle]:
        for key in required_keys:
            if key not in bundle:
                raise ValueError(f"Missing model bundle key: {key}")

    if rf_bundle["feature_names"] != dt_bundle["feature_names"]:
        raise ValueError(
            "Random Forest and Decision Tree feature orders do not match."
        )

    if set(rf_bundle["feature_names"]) != set(FEATURE_NAMES):
        raise ValueError(
            "The extractor features do not match the trained model."
        )

    return rf_bundle, dt_bundle


try:
    rf_bundle, dt_bundle = load_models()
except Exception as error:
    st.error(f"Unable to load models: {error}")
    st.stop()


# ---------- HEADER ----------
st.markdown(
    f"""
    <div class="header-box">
        {logo_html}
        <div class="main-title">CatchAPhish</div>
        <div class="sub-heading">A Phishing Website Checker</div>
        <div class="subtitle">This Website exposes Hidden Threats on URLs Before You Click.</div>
        <div class="subtitle">Real-Time Phishing Detection &amp; Dual-Model Risk Scoring.</div>
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# ---------- MAIN CONTENT ----------
left_col, right_col = st.columns([1, 1.4], gap="large")


# ---------- WEBSITE SCANNER ----------
with left_col:
    st.subheader("Website Scanner")
    st.write(
        "Paste a URL below to check if a link is safe or a phishing scam"
    )

    with st.form("scan_form"):
        url = st.text_input(
            "Website URL",
            placeholder="https://example.com"
        )

        scan_button = st.form_submit_button(
            "Scan Website",
            use_container_width=True
        )


# ---------- SCAN RESULTS ----------
with right_col:
    st.subheader("Scan Results")

    if not scan_button:
        st.info(
            "Enter a URL on the left and click **Scan Website** "
            "to view the results here."
        )

    else:
        if not url.strip():
            st.warning("Please enter a website URL.")

        else:
            try:
                with st.spinner(
                    "Extracting website features and analyzing..."
                ):
                    features = extract_features_30(url.strip())

                    feature_names = rf_bundle["feature_names"]

                    missing_names = set(feature_names) - set(features.keys())
                    extra_names = set(features.keys()) - set(feature_names)

                    if missing_names or extra_names:
                        raise ValueError(
                            f"Feature mismatch. Missing: {missing_names}. "
                            f"Extra: {extra_names}."
                        )

                    input_data = pd.DataFrame(
                        [[features[name] for name in feature_names]],
                        columns=feature_names
                    )

                    fill_values = pd.Series(rf_bundle["fill_values"])

                    input_data = input_data.fillna(
                        fill_values
                    ).astype(float)

                    # Random Forest prediction
                    rf_model = rf_bundle["model"]
                    rf_prediction = rf_model.predict(input_data)[0]

                    probabilities = rf_model.predict_proba(input_data)[0]
                    classes = list(rf_model.classes_)

                    if -1 not in classes:
                        raise ValueError(
                            "Phishing class (-1) not found in Random Forest model."
                        )

                    phishing_index = classes.index(-1)

                    risk_score = float(
                        probabilities[phishing_index] * 100
                    )

                    # Risk classification
                    if risk_score < 30:
                        risk_level = "LOW RISK"
                    elif risk_score < 50:
                        risk_level = "MEDIUM RISK"
                    else:
                        risk_level = "HIGH RISK"

                    # Decision Tree prediction
                    dt_prediction = dt_bundle["model"].predict(input_data)[0]

                st.caption(f"Scanned URL: {url.strip()}")

                # ---------- MODEL RESULTS ----------
                rf_is_phishing = rf_prediction == -1
                dt_is_phishing = dt_prediction == -1

                rf_is_suspicious = (
                    (not rf_is_phishing) and (risk_score >= 30)
                )

                dt_is_suspicious = (
                    (not dt_is_phishing) and (risk_score >= 30)
                )

                rf_is_legitimate = (
                    (not rf_is_phishing) and (not rf_is_suspicious)
                )

                dt_is_legitimate = (
                    (not dt_is_phishing) and (not dt_is_suspicious)
                )

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("### Random Forest")

                    if rf_is_phishing:
                        st.error("Potential Phishing")
                    elif rf_is_suspicious:
                        st.warning(
                            "Suspicious - Precaution is advised!"
                        )
                    else:
                        st.success("Likely Legitimate")

                with col2:
                    st.markdown("### Decision Tree")

                    if dt_is_phishing:
                        st.error("Potential Phishing")
                    elif dt_is_suspicious:
                        st.warning(
                            "Suspicious - Precaution is advised!"
                        )
                    else:
                        st.success("Likely Legitimate")

                # ---------- MODEL AGREEMENT ----------
                st.subheader("Model Agreement")

                if rf_is_phishing and dt_is_phishing:
                    st.error(
                        "Both models identified the website as "
                        "POTENTIALLY PHISHING."
                    )

                elif rf_is_suspicious and dt_is_suspicious:
                    st.warning(
                        "Both models flagged the website as SUSPICIOUS. "
                        "Precaution is advised!"
                    )

                elif rf_is_legitimate and dt_is_legitimate:
                    st.success(
                        "Both models classified the website as "
                        "LIKELY LEGITIMATE."
                    )

                else:
                    st.warning(
                        "The models produced different assessments. "
                        "The result requires further investigation."
                    )

                # ---------- URL RISK ASSESSMENT ----------
                st.divider()
                st.subheader("URL Risk Assessment")

                st.metric(
                    label="Phishing Risk Score",
                    value=f"{risk_score:.2f}%"
                )

                st.progress(
                    min(max(risk_score / 100, 0.0), 1.0)
                )

                if risk_level == "LOW RISK":
                    st.success(
                        "LOW RISK - The model estimates a relatively "
                        "low phishing risk."
                    )

                elif risk_level == "MEDIUM RISK":
                    st.warning(
                        "MEDIUM RISK - Take precaution when using "
                        "this website. Further investigation is recommended."
                    )

                else:
                    st.error(
                        "HIGH RISK - The model estimates a high phishing "
                        "risk. Avoid entering sensitive information."
                    )

                st.caption(
                    "This score is the Random Forest model's estimated "
                    "probability for the phishing class (-1). It is not "
                    "a calibrated guarantee of the website's actual "
                    "safety or maliciousness."
                )

                st.divider()

                # ---------- MODEL INFORMATION ----------
                st.info(
                    "Unavailable features are replaced using "
                    "the values learned from the training dataset. "
                    "The model receives all 30 features, but "
                    "unavailable features do not provide "
                    "new information about the scanned website."
                )

                st.warning(
                    "This system is an experimental machine learning "
                    "classifier. A legitimate prediction does not "
                    "guarantee that a website is safe."
                )

            except Exception as error:
                st.error(f"Unable to scan this URL: {error}")


# ---------- PHISHING INFORMATION ----------
st.divider()

with st.expander(
    "ℹ What is Phishing and Why is it Dangerous?",
    expanded=False
):
    st.markdown("### What is Phishing?")

    st.write(
        "**Phishing** is a type of cyberattack where attackers create "
        "fake websites, messages, or emails that imitate trusted "
        "organizations to trick users into giving up sensitive data."
    )

    st.markdown("### Possible Threats & Risks")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown(
            "**1. Identity Theft & Credential Harvesting**"
        )

        st.write(
            "Attackers steal usernames, passwords, and personal details "
            "to take over accounts or impersonate you."
        )

        st.markdown("**2. Financial Fraud & Loss**")

        st.write(
            "Fake login and payment pages can expose bank accounts, "
            "credit cards, and e-wallet credentials."
        )

    with col_b:
        st.markdown(
            "**3. Malware & Ransomware Deployment**"
        )

        st.write(
            "Malicious links or downloads can infect devices with "
            "spyware, trojans, or file-locking ransomware."
        )

        st.markdown("**4. Data & Privacy Breach**")

        st.write(
            "Compromised accounts can lead to unauthorized access "
            "to private files, messages, and contacts."
        )

    st.info(
        "**Tip:** Double-check unfamiliar links, avoid entering "
        "sensitive info on suspicious pages, and turn on "
        "Two-Factor Authentication (2FA) whenever possible."
    )


# ---------- FOOTER ----------
st.divider()

st.markdown(
    '<div class="footer">'
    'Phishing Website Detection System<br>'
    'Random Forest and Decision Tree - Used Classification Algorithm'
    '</div>',
    unsafe_allow_html=True
)
