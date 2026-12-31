import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Diabetes Risk Prediction", page_icon="🩺", layout="wide")

# ---------- STYLISH THEME ----------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
}
h1 {
    text-align: center;
    color: #00e5ff !important;
    font-size: 44px !important;
    font-weight: 800 !important;
}
h2, h3, p, label, .stMarkdown {
    color: white !important;
}
.subtitle {
    text-align: center;
    font-size: 18px;
    color: #d6f6ff;
    margin-bottom: 30px;
}
.stNumberInput input {
    background-color: rgba(255,255,255,0.12) !important;
    color: white !important;
    border-radius: 12px !important;
    border: 1px solid #00e5ff !important;
    font-weight: bold;
}
.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #ff416c, #ff4b2b);
    color: white !important;
    font-size: 20px;
    font-weight: bold;
    border-radius: 15px;
    padding: 14px;
    border: none;
    margin-top: 15px;
}
.stButton > button:hover {
    transform: scale(1.02);
    color: white !important;
}
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.1);
    padding: 15px;
    border-radius: 15px;
    border: 1px solid #00e5ff;
}
[data-testid="stMetricValue"], [data-testid="stMetricLabel"] {
    color: white !important;
}
</style>
""", unsafe_allow_html=True)

# ---------- LOAD DATA FROM INTERNET ----------
url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
df = pd.read_csv(url)

if "Pregnancies" in df.columns:
    df = df.drop(columns=["Pregnancies"])

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))

# ---------- UI ----------
st.title("🩺 Diabetes Risk Classification")
st.markdown('<p class="subtitle">Enter patient details and predict diabetes risk using Machine Learning</p>', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)
col1.metric("📊 Total Records", len(df))
col2.metric("🎯 Model Accuracy", f"{accuracy*100:.2f}%")
col3.metric("🤖 Model", "Logistic Regression")

st.markdown("---")
st.subheader("📝 Enter Patient Details")

c1, c2 = st.columns(2)

with c1:
    glucose = st.number_input("Glucose", min_value=0, max_value=300, value=120)
    bp = st.number_input("Blood Pressure", min_value=0, max_value=200, value=70)
    skin = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)
    insulin = st.number_input("Insulin", min_value=0, max_value=900, value=80)

with c2:
    bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=28.0)
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
    age = st.number_input("Age", min_value=1, max_value=120, value=33)

if st.button("🔍 Predict Risk"):
    data = [[glucose, bp, skin, insulin, bmi, dpf, age]]
    data_scaled = scaler.transform(data)
    prediction = model.predict(data_scaled)[0]
    probability = model.predict_proba(data_scaled)[0][1] * 100

    st.markdown("---")
    if prediction == 1:
        st.error("⚠️ High Risk of Diabetes")
        st.warning(f"Probability: {probability:.2f}%")
    else:
        st.success("✅ Low Risk of Diabetes")
        st.info(f"Probability: {probability:.2f}%")

    st.progress(int(probability))

st.markdown("---")
st.subheader("📋 Sample Dataset")
st.dataframe(df.head(10), use_container_width=True)

st.markdown('<p style="text-align:center; color:#bdefff;">Made with Python • Streamlit • Scikit-Learn</p>', unsafe_allow_html=True)