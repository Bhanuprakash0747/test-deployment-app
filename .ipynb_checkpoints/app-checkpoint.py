import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix, classification_report

st.title("Adult Income Classification App")

# Upload CSV
uploaded_file = st.file_uploader("Upload Test CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    df.columns = df.columns.str.strip()

    st.write("Dataset Preview")
    st.dataframe(df.head())

    # Model selection
    model_name = st.selectbox(
        "Choose Model",
        ["Logistic Regression","Decision Tree","KNN",
         "Naive Bayes","Random Forest","XGBoost"]
    )

    # Load model
    model = joblib.load(f"model/{model_name}.pkl")

    # Encode dataset like training
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()

    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = le.fit_transform(df[col])

    X = df.drop("salary", axis=1)
    y = df["salary"]

    y = le.fit_transform(y)

    # Prediction
    y_pred = model.predict(X)

    st.subheader("Confusion Matrix")
    st.write(confusion_matrix(y, y_pred))

    st.subheader("Classification Report")
    st.text(classification_report(y, y_pred))
