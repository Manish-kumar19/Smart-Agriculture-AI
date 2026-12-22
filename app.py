import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import json
from PIL import Image, ImageOps

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Smart Agriculture AI",
    page_icon="🌱",
    layout="wide"
)

# ==========================================
# LOAD IMAGE ON TOP
# ==========================================

try:
    st.image("smart_agriculture_ai.jpg", use_container_width=True)
except Exception:
    pass

# ==========================================
# LOAD TRAINED MODELS
# ==========================================

@st.cache_resource
def load_models():
    crop_model = joblib.load("models/crop_model.pkl")
    disease_model = tf.keras.models.load_model("models/potato_disease_model.keras")

    with open("models/disease_classes.json", "r") as file:
        disease_classes = json.load(file)

    if disease_model.output_shape[-1] != len(disease_classes):
        raise ValueError(
            "Number of model outputs does not match the number of disease classes."
        )

    return crop_model, disease_model, disease_classes


try:
    crop_model, disease_model, disease_classes = load_models()
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()


# ==========================================
# LEAF VALIDATION & PREDICTION FUNCTIONS
# ==========================================

def is_likely_leaf(pil_image):
    """Checks if the image contains natural green or yellow-brown leaf tones."""
    small_img = pil_image.resize((128, 128))
    arr = np.array(small_img, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    green_pixels = (g > r * 1.05) & (g > b * 1.05)
    yellow_brown_pixels = (r > b * 1.2) & (g > b * 1.1) & (r < 245)

    leaf_ratio = np.mean(green_pixels | yellow_brown_pixels)
    return leaf_ratio > 0.15


def predict_potato_disease(image):
    image = image.convert("RGB")
    image = image.resize((224, 224), Image.Resampling.BILINEAR)

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    predictions = disease_model.predict(image_array, verbose=0)[0]
    predicted_index = int(np.argmax(predictions))
    predicted_disease = disease_classes[predicted_index]
    confidence = float(predictions[predicted_index] * 100)

    return predicted_disease, confidence, predictions


# ==========================================
# DISEASE TREATMENT RECOMMENDATIONS
# ==========================================

treatments = {
    "Potato___Early_blight": [
        "Remove heavily affected leaves.",
        "Avoid overhead irrigation where possible.",
        "Maintain proper plant spacing and airflow.",
        "Use a locally registered fungicide if recommended by an agricultural expert."
    ],
    "Potato___Late_blight": [
        "Inspect nearby potato plants for symptoms.",
        "Remove infected plant material safely.",
        "Avoid working in wet foliage.",
        "Seek local agricultural advice about registered late blight control measures."
    ],
    "Potato___healthy": [
        "No visible disease detected by the model.",
        "Continue regular crop monitoring.",
        "Maintain proper irrigation.",
        "Provide balanced plant nutrition."
    ]
}

# ==========================================
# MAIN HEADER & NAVIGATION
# ==========================================

st.title("🌱 Smart Agriculture AI System")
st.write("An integrated Artificial Intelligence system for crop recommendation and potato leaf disease detection.")
st.divider()

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Choose an option",
    ["Home", "Crop Recommendation", "Potato Disease Detection"]
)

# ==========================================
# HOME PAGE
# ==========================================

if page == "Home":
    st.header("Welcome to Smart Agriculture AI")
    st.write("This application combines Machine Learning and Deep Learning to support agricultural decisions.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🌾 Crop Recommendation")
        st.write("Enter soil nutrients and environmental conditions to receive a suitable crop recommendation.")
    with col2:
        st.subheader("🥔 Potato Disease Detection")
        st.write("Upload a potato leaf image to identify Early Blight, Late Blight, or Healthy leaves.")

    st.divider()
    st.success("Both AI models are loaded and ready to use!")

# ==========================================
# CROP RECOMMENDATION PAGE
# ==========================================

elif page == "Crop Recommendation":
    st.header("🌾 Crop Recommendation System")
    st.write("Enter the soil and climate information below.")

    col1, col2 = st.columns(2)
    with col1:
        nitrogen = st.number_input("Nitrogen (N)", min_value=0.0, max_value=200.0, value=90.0)
        phosphorus = st.number_input("Phosphorus (P)", min_value=0.0, max_value=200.0, value=42.0)
        potassium = st.number_input("Potassium (K)", min_value=0.0, max_value=250.0, value=43.0)
        temperature = st.number_input("Temperature (°C)", min_value=-10.0, max_value=60.0, value=25.0)

    with col2:
        humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=80.0)
        ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5)
        rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=5000.0, value=200.0)

    if st.button("Recommend Crop", type="primary"):
        input_data = pd.DataFrame(
            [[nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall]],
            columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
        )

        prediction = crop_model.predict(input_data)
        st.success(f"Recommended Crop: {prediction[0].upper()}")

        probabilities = crop_model.predict_proba(input_data)[0]
        results = pd.DataFrame({
            "Crop": crop_model.classes_,
            "Probability (%)": probabilities * 100
        }).sort_values(by="Probability (%)", ascending=False)

        st.subheader("Top Crop Predictions")
        st.dataframe(
            results.head(5).style.format({"Probability (%)": "{:.2f}%"}),
            use_container_width=True
        )

# ==========================================
# POTATO DISEASE DETECTION PAGE
# ==========================================

elif page == "Potato Disease Detection":
    st.header("🥔 Potato Leaf Disease Detection")
    st.write("Upload a clear image of a potato leaf to detect possible disease.")

    uploaded_file = st.file_uploader(
        "Upload Potato Leaf Image",
        type=["jpg", "jpeg", "png", "webp", "jfif"]
    )

    if uploaded_file is not None:
        try:
            uploaded_file.seek(0)
            raw_image = Image.open(uploaded_file)
            image = ImageOps.exif_transpose(raw_image).convert("RGB")

            st.image(image, caption="Uploaded Image", width=350)

            if st.button("Detect Disease", type="primary"):
                with st.spinner("Analyzing image..."):
                    if not is_likely_leaf(image):
                        st.error("❌ Not a Leaf! Please upload a clear image of a potato leaf.")
                        st.stop()

                    disease, confidence, predictions = predict_potato_disease(image)

                if disease.lower() == "not_a_leaf" or confidence < 80.0:
                    st.error(
                        f"❌ Not a Leaf (or image is unclear). Confidence: {confidence:.2f}%. "
                        "Please upload a close-up photo of a single potato leaf."
                    )
                    st.stop()

                st.subheader("Prediction Result")

                display_disease = (
                    disease.replace("Potato___", "")
                    .replace("_", " ")
                    .title()
                )

                st.success(f"Detected Class: {display_disease}")
                st.metric("Model Confidence", f"{confidence:.2f}%")

                st.subheader("Prediction Probabilities")

                probability_df = pd.DataFrame({
                    "Disease": [
                        c.replace("Potato___", "").replace("_", " ").title()
                        for c in disease_classes
                    ],
                    "Confidence (%)": predictions * 100
                }).sort_values(by="Confidence (%)", ascending=False)

                st.dataframe(
                    probability_df.style.format({"Confidence (%)": "{:.2f}%"}),
                    use_container_width=True
                )

                st.bar_chart(probability_df.set_index("Disease"))

                st.subheader("Recommended Actions")

                if confidence < 85:
                    st.warning(
                        "The prediction is not fully certain. "
                        "Please verify the result before taking action."
                    )
                else:
                    st.info(
                        "This is an AI-based prediction, "
                        "not a confirmed plant disease diagnosis."
                    )

                for treatment in treatments.get(
                    disease, ["Consult a local agricultural expert."]
                ):
                    st.write("✅", treatment)

                st.divider()
                st.caption(
                    "Note: Prediction confidence is not the same "
                    "as verified diagnostic accuracy. Results can "
                    "be affected by image quality, lighting, "
                    "background and training data."
                )

        except Exception as e:
            st.error(f"Could not load or process this image. Please try another file. (Details: {e})")

# ==========================================
