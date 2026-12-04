# ==========================================
# PHISHING WEBSITE DETECTION SYSTEM
# STREAMLIT APPLICATION - 30 FEATURES
# RANDOM FOREST AND SVM
# ==========================================

import html
from pathlib import Path

import streamlit as st
import pandas as pd
import joblib

from feature_extraction_30 import (
    extract_features_30,
    FEATURE_NAMES
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Phishing Website Checker",
    page_icon="🛡️",
    layout="centered"
)


# ==========================================
# CUSTOM CSS (loaded from design.css)
# ==========================================

css_path = Path(__file__).parent / "design.css"

st.markdown(
    f"<style>{css_path.read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True
)


# ==========================================
# LOAD MODEL BUNDLES
# ==========================================

@st.cache_resource
def load_models():

    rf_bundle = joblib.load(
        "random_forest_30_model.pkl"
    )

    svm_bundle = joblib.load(
        "svm_30_model.pkl"
    )

    # Verify bundle structure
    required_keys = [
        "model",
        "feature_names",
        "fill_values",
        "unavailable_features"
    ]

    for bundle in [rf_bundle, svm_bundle]:

        for key in required_keys:

            if key not in bundle:
                raise ValueError(
                    f"Missing model bundle key: {key}"
                )

    # Verify both models use the same features
    if rf_bundle["feature_names"] != svm_bundle["feature_names"]:
        raise ValueError(
            "Random Forest and SVM feature orders do not match."
        )

    if rf_bundle["fill_values"] != svm_bundle["fill_values"]:
        raise ValueError(
            "Random Forest and SVM replacement values do not match."
        )

    # Verify compatibility with extractor
    if set(rf_bundle["feature_names"]) != set(FEATURE_NAMES):
        raise ValueError(
            "The extractor features do not match the trained model."
        )

    return rf_bundle, svm_bundle


try:

    rf_bundle, svm_bundle = load_models()

except Exception as error:

    st.error(f"Unable to load models: {error}")
    st.stop()


# ==========================================
# CONCLUSION BUILDER
# ==========================================

def build_conclusion(
    rf_prediction,
    svm_prediction,
    risk_score,
    risk_level,
    unavailable_count
):
    """
    Combine both model predictions, the risk score and the
    feature reliability into one plain-language conclusion.
    Returns: level, title, summary, reasons, advice
    """

    rf_phishing = rf_prediction == -1
    svm_phishing = svm_prediction == -1
    low_reliability = unavailable_count >= 10

    # ---- Reasons shown to the user ----
    reasons = [
        "Random Forest classified the website as "
        + ("potentially phishing." if rf_phishing else "likely legitimate."),

        "SVM classified the website as "
        + ("potentially phishing." if svm_phishing else "likely legitimate."),

        f"The Random Forest phishing risk score is {risk_score:.1f}%, "
        f"which is in the {risk_level.lower()} range."
    ]

    if low_reliability:
        reasons.append(
            f"{unavailable_count} of 30 features could not be extracted "
            "(the website may be offline, unreachable or blocking "
            "automated requests), so this result is less reliable."
        )

    # ---- Final verdict ----
    if rf_phishing and svm_phishing:

        level = "danger"
        title = "Likely phishing website"
        summary = (
            "Both models flagged this website as having characteristics "
            "commonly found in phishing websites."
        )
        advice = [
            "Do not enter passwords, card numbers or personal information.",
            "Do not download files or click links on the page.",
            "If you received this link by email or message, "
            "report it and delete the message."
        ]

    elif (
        not rf_phishing
        and not svm_phishing
        and risk_score < 30
        and not low_reliability
    ):

        level = "safe"
        title = "Likely legitimate website"
        summary = (
            "Both models classified this website as legitimate and the "
            "estimated phishing risk is low."
        )
        advice = [
            "No strong phishing indicators were found, but this is "
            "not a guarantee of safety.",
            "Still check that the address is spelled correctly "
            "before signing in.",
            "Type the address yourself or use a bookmark for banking "
            "and other sensitive sites."
        ]

    else:

        level = "warn"
        title = "Suspicious or inconclusive"

        if rf_phishing != svm_phishing:
            summary = (
                "The two models disagree, so the system cannot give "
                "a confident answer."
            )
        elif low_reliability:
            summary = (
                "The models lean legitimate, but too much website "
                "information was unavailable to be confident."
            )
        else:
            summary = (
                "The models did not flag this website, but the phishing "
                "risk score is not low enough to treat it as safe."
            )

        advice = [
            "Treat this website with caution until you can verify it.",
            "Check the domain spelling and look for unusual "
            "characters or extra words.",
            "Avoid entering sensitive information unless you are sure "
            "the website is genuine."
        ]

    return level, title, summary, reasons, advice


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">'
    '🛡️ Phishing Website Checker'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning-Based Website Detection System'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# WEBSITE SCANNER
# ==========================================

st.subheader("Website Scanner")

st.write(
    "Enter a website URL below to determine "
    "whether it has characteristics commonly "
    "associated with phishing websites."
)

with st.form("scan_form"):

    url = st.text_input(
        "Website URL",
        placeholder="https://example.com"
    )

    scan_button = st.form_submit_button(
        "🔍 Scan Website",
        use_container_width=True
    )


# ==========================================
# SCAN PROCESS
# ==========================================

if scan_button:

    if not url.strip():

        st.warning("Please enter a website URL.")

    else:

        try:

            with st.spinner(
                "Extracting website features and analyzing..."
            ):

                # ==================================
                # STEP 1: EXTRACT 30 FEATURES
                # ==================================

                features = extract_features_30(
                    url.strip()
                )

                # ==================================
                # STEP 2: CHECK FEATURE COMPATIBILITY
                # ==================================

                feature_names = rf_bundle["feature_names"]

                missing_names = (
                    set(feature_names) - set(features.keys())
                )

                extra_names = (
                    set(features.keys()) - set(feature_names)
                )

                if missing_names or extra_names:

                    raise ValueError(
                        f"Feature mismatch. "
                        f"Missing: {missing_names}. "
                        f"Extra: {extra_names}."
                    )

                # ==================================
                # STEP 3: PREPARE MODEL INPUT
                # ==================================

                input_data = pd.DataFrame(
                    [[features[name] for name in feature_names]],
                    columns=feature_names
                )

                fill_values = pd.Series(
                    rf_bundle["fill_values"]
                )

                input_data = input_data.fillna(
                    fill_values
                )

                input_data = input_data.astype(float)

                # ==================================
                # STEP 4: RANDOM FOREST PREDICTION
                # ==================================

                rf_prediction = rf_bundle["model"].predict(
                    input_data
                )[0]

                # ==================================
                # STEP 4.1: CALCULATE URL RISK SCORE
                # ==================================

                rf_model = rf_bundle["model"]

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

                if risk_score < 30:
                    risk_level = "LOW RISK"

                elif risk_score < 70:
                    risk_level = "MEDIUM RISK"

                else:
                    risk_level = "HIGH RISK"

                # ==================================
                # STEP 5: SVM PREDICTION
                # ==================================

                svm_prediction = svm_bundle["model"].predict(
                    input_data
                )[0]

                # ==================================
                # STEP 6: COUNT FEATURE AVAILABILITY
                # ==================================

                available_count = sum(
                    value is not None
                    for value in features.values()
                )

                unavailable_count = (
                    len(features) - available_count
                )

            # ======================================
            # DISPLAY SCAN RESULTS
            # ======================================

            st.divider()

            # ======================================
            # FINAL CONCLUSION
            # ======================================

            (
                conclusion_level,
                conclusion_title,
                conclusion_summary,
                conclusion_reasons,
                conclusion_advice
            ) = build_conclusion(
                rf_prediction,
                svm_prediction,
                risk_score,
                risk_level,
                unavailable_count
            )

            st.subheader("Conclusion")

            st.markdown(
                f"""
                <div class="result-card result-{conclusion_level}">
                    <p class="verdict">{conclusion_title}</p>
                    <p class="detail">{conclusion_summary}</p>
                    <code class="scanned-url">{html.escape(url.strip())}</code>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown("**Why this result**")

            for reason in conclusion_reasons:
                st.markdown(f"- {reason}")

            st.markdown("**What you should do**")

            for tip in conclusion_advice:
                st.markdown(f"- {tip}")

            st.divider()

            st.subheader("Scan Results")

            st.caption(
                f"Scanned URL: {url.strip()}"
            )

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("### Random Forest")

                if rf_prediction == -1:

                    st.error(
                        "⚠️ Potential Phishing"
                    )

                else:

                    st.success(
                        "✅ Likely Legitimate"
                    )

            with col2:

                st.markdown("### SVM")

                if svm_prediction == -1:

                    st.error(
                        "⚠️ Potential Phishing"
                    )

                else:

                    st.success(
                        "✅ Likely Legitimate"
                    )

            # ======================================
            # MODEL AGREEMENT
            # ======================================

            st.subheader("Model Agreement")

            if rf_prediction == svm_prediction:

                if rf_prediction == -1:

                    st.error(
                        "Both models identified the "
                        "website as potentially phishing."
                    )

                else:

                    st.success(
                        "Both models classified the "
                        "website as likely legitimate."
                    )

            else:

                st.warning(
                    "The models produced different predictions. "
                    "The result requires further investigation."
                )

            # ======================================
            # URL RISK ASSESSMENT
            # ======================================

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
                    "🟢 LOW RISK - The model estimates a relatively low phishing risk."
                )

            elif risk_level == "MEDIUM RISK":

                st.warning(
                    "🟡 MEDIUM RISK - Exercise caution. Further investigation is recommended."
                )

            else:

                st.error(
                    "🔴 HIGH RISK - The model estimates a high phishing risk. "
                    "Avoid entering sensitive information."
                )

            st.caption(
                "This score is the Random Forest model's estimated probability "
                "for the phishing class (-1). It is not a calibrated guarantee "
                "of the website's actual safety or maliciousness."
            )

            # ======================================
            # FEATURE AVAILABILITY
            # ======================================

            st.divider()

            st.subheader("Feature Extraction Summary")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Features",
                "30"
            )

            col2.metric(
                "Available",
                available_count
            )

            col3.metric(
                "Unavailable",
                unavailable_count
            )

            # ======================================
            # FEATURE DETAILS
            # ======================================

            with st.expander(
                "View All 30 Extracted Features",
                expanded=True
            ):

                feature_rows = []

                for number, name in enumerate(
                    feature_names,
                    start=1
                ):

                    original_value = features[name]

                    model_value = input_data.iloc[0][name]

                    if original_value is None:

                        status = "Unavailable - Imputed"

                        displayed_value = "Unavailable"

                    else:

                        status = "Available"

                        displayed_value = original_value

                    feature_rows.append({
                        "No.": number,
                        "Feature": name,
                        "Extracted Value": displayed_value,
                        "Model Input": model_value,
                        "Status": status
                    })

                feature_table = pd.DataFrame(
                    feature_rows
                )

                st.dataframe(
                    feature_table,
                    use_container_width=True,
                    hide_index=True
                )

            # ======================================
            # IMPORTANT INFORMATION
            # ======================================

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

            st.error(
                f"Unable to scan this URL: {error}"
            )


# ==========================================
# HOW THE SYSTEM WORKS
# ==========================================

with st.expander("How Does the System Work?"):

    st.write("**1. URL Input**")

    st.write(
        "The user enters a website URL into the application."
    )

    st.write("**2. Feature Extraction**")

    st.write(
        "The system extracts 30 website characteristics "
        "using URL analysis, HTML inspection, SSL checks, "
        "WHOIS information, and DNS queries."
    )

    st.write("**3. Feature Preprocessing**")

    st.write(
        "Unavailable features are replaced using the "
        "training-set values saved with the models."
    )

    st.write("**4. Machine Learning Prediction**")

    st.write(
        "The extracted features are analyzed by "
        "Random Forest and SVM."
    )

    st.write("**5. Scan Results**")

    st.write(
        "The application displays both predictions, "
        "the Random Forest phishing risk score, model agreement, "
        "and all 30 extracted features."
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    '<div class="footer">'
    'Phishing Website Detection System<br>'
    'Random Forest and SVM | 30-Feature Classification'
    '</div>',
    unsafe_allow_html=True
)
