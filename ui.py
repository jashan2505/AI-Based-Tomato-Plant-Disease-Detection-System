
import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
import matplotlib.pyplot as plt
import base64

# =============================
# PAGE CONFIG
# =============================
st.set_page_config(
    page_title="Plant Disease AI",
    layout="wide"
)

# =============================
# LOAD IMAGE FUNCTION
# =============================
def get_base64(image_path):
    with open(image_path, "rb") as img:
        return base64.b64encode(img.read()).decode()

# =============================
# BACKGROUND IMAGE
# =============================
bg_image = get_base64(
    r"C:\Users\Acer\OneDrive\Desktop\backyy.jpg"
)

# =============================
# RIGHT SIDE IMAGE
# =============================
right_image_path = r"C:\Users\Acer\OneDrive\Desktop\tomatoui.jpg"

# =============================
# CUSTOM CSS
# =============================
st.markdown(f"""
<style>

/* App Background */
.stApp {{
    background-image: url("data:image/jpg;base64,{bg_image}");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}}

/* Main Title */
.big-title {{
    font-size: 48px !important;
    font-weight: bold;
    color: white;
    text-align: center;
    text-shadow: 3px 3px 10px rgba(0,0,0,0.8);
}}

/* Subtitle */
.subtitle {{
    font-size: 22px;
    color: white;
    text-align: center;
    margin-bottom: 25px;
    text-shadow: 2px 2px 8px rgba(0,0,0,0.7);
}}

/* Glass Card */
.card {{
    background: rgba(0, 0, 0, 0.45);
    backdrop-filter: blur(12px);
    padding: 25px;
    border-radius: 20px;
    border: 1px solid rgba(255,255,255,0.2);
    box-shadow: 0 8px 32px rgba(0,0,0,0.35);
}}

/* Sidebar */
section[data-testid="stSidebar"] {{
    background: rgba(0,0,0,0.35);
    backdrop-filter: blur(10px);
}}

/* Sidebar text */
section[data-testid="stSidebar"] * {{
    color: white !important;
}}

/* Slider label */
.stSlider label {{
    color: #00FF99 !important;
    font-weight: bold;
    font-size: 18px;
}}

/* Slider numbers */
.stSlider div[data-baseweb="slider"] span {{
    color: yellow !important;
    font-weight: bold;
}}

/* Checkbox */
.stCheckbox label {{
    color: cyan !important;
    font-weight: bold;
}}

/* Text */
h1, h2, h3, h4, h5, h6, p, label, span {{
    color: white !important;
}}

/* File uploader */
[data-testid="stFileUploader"] {{
    background: rgba(255,255,255,0.08);
    padding: 12px;
    border-radius: 12px;
}}

/* Metric box */
[data-testid="stMetric"] {{
    background: rgba(255,255,255,0.1);
    padding: 15px;
    border-radius: 12px;
}}

</style>
""", unsafe_allow_html=True)

# =============================
# LOAD MODEL
# =============================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "plant_disease_model_tomato.h5"
    )

model = load_model()

# =============================
# CLASS NAMES
# =============================
class_names = [
    'Tomato_Bacterial_spot',
    'Tomato_Early_blight',
    'Tomato_Late_blight',
    'Tomato_Leaf_Mold',
    'Tomato_Septoria_leaf_spot',
    'Tomato_Spider_mites_Two_spotted_spider_mite',
    'Tomato__Target_Spot',
    'Tomato__Tomato_YellowLeaf__Curl_Virus',
    'Tomato__Tomato_mosaic_virus',
    'Tomato_healthy'
]

# =============================
# HEADER
# =============================
st.markdown(
    '<p class="big-title">🌿 Smart Plant Disease Detector</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">AI-Based Tomato Leaf Disease Classification</p>',
    unsafe_allow_html=True
)

# =============================
# SIDEBAR
# =============================
st.sidebar.title("⚙️ Controls")

threshold = st.sidebar.slider(
    "Confidence Threshold (%)",
    0,
    100,
    50
)

show_top3 = st.sidebar.checkbox(
    "Show Top 3 Predictions",
    True
)

# =============================
# MAIN LAYOUT
# =============================
left_col, right_col = st.columns([2,1])

# =============================
# LEFT COLUMN
# =============================
with left_col:

    st.markdown('<div class="card">', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "📤 Upload Tomato Leaf Image",
        type=["jpg", "png", "jpeg"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file)

        st.image(
            image,
            caption="Uploaded Tomato Leaf",
            use_container_width=True
        )

        # =============================
        # PREDICTION
        # =============================
        with st.spinner("🔍 Analyzing Image..."):

            img = image.resize((128, 128))
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            prediction = model.predict(img_array)[0]

            predicted_index = np.argmax(prediction)
            confidence = prediction[predicted_index] * 100

            predicted_class = class_names[predicted_index]
            clean_name = predicted_class.replace("_", " ")

        # =============================
        # RESULT
        # =============================
        if confidence >= threshold:
            st.success(f"🌱 Prediction: {clean_name}")
        else:
            st.warning("⚠️ Low Confidence Prediction")

        st.metric(
            label="Confidence",
            value=f"{confidence:.2f}%"
        )

        # =============================
        # TOP 3 PREDICTIONS
        # =============================
        if show_top3:

            st.subheader("🏆 Top 3 Predictions")

            top3 = np.argsort(prediction)[-3:][::-1]

            for i in top3:
                st.write(
                    f"{class_names[i].replace('_',' ')} → {prediction[i]*100:.2f}%"
                )

        # =============================
        # GRAPH BELOW UPLOAD BOX
        # =============================
        st.subheader("📊 Disease Probability Graph")

        fig, ax = plt.subplots(figsize=(10,5))

        fig.patch.set_alpha(0)
        ax.set_facecolor((0,0,0,0))

        bars = ax.barh(class_names, prediction)

        # Different bar colors
        colors = [
            '#00FF99', '#FFCC00', '#FF6666', '#66B3FF', '#FF99FF',
            '#99FF99', '#FF9966', '#00CCFF', '#CC99FF', '#FFFF66'
        ]

        for bar, color in zip(bars, colors):
            bar.set_color(color)

        ax.set_xlabel("Probability", color='white')
        ax.set_title("Model Confidence", color='white')

        ax.tick_params(axis='x', colors='white')
        ax.tick_params(axis='y', colors='white')

        st.pyplot(fig)

    st.markdown('</div>', unsafe_allow_html=True)

# =============================
# RIGHT COLUMN IMAGE
# =============================
with right_col:

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.image(
        right_image_path,
        caption="🍅 Tomato Disease Detection",
        use_container_width=True
    )

    st.markdown("### 🌱 About Project")

    st.write(
        "This AI system detects tomato leaf diseases using a CNN deep learning model trained on the PlantVillage dataset."
    )

    st.markdown('</div>', unsafe_allow_html=True)

# =============================
# FOOTER
# =============================
st.markdown("---")

st.markdown(
    "<h4 style='text-align:center; color:white;'>🚀 Built with Streamlit & TensorFlow</h4>",
    unsafe_allow_html=True
)
