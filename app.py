import streamlit as st
import pandas as pd
import pickle
from sklearn.ensemble import RandomForestRegressor

# ---------------------------
# Load the trained Random Forest model
# ---------------------------
@st.cache_resource
def load_model():
    model_path = "random_forest_model.pkl"
    try:
        with open(model_path, "rb") as file:
            model = pickle.load(file)
        return model
    except FileNotFoundError:
        st.error("❌ Model file not found. Please ensure 'random_forest_model.pkl' exists in the project directory.")
        return None
    except Exception as e:
        st.error(f"⚠️ Error loading model: {e}")
        return None


# ---------------------------
# Predict BTC closing price
# ---------------------------
def predict_btc_price(model, input_data: pd.DataFrame) -> float:
    try:
        prediction = model.predict(input_data)
        return round(prediction[0], 2)
    except Exception as e:
        st.error(f"⚠️ Prediction failed: {e}")
        return None


# ---------------------------
# Streamlit App Layout
# ---------------------------
def main():
    st.set_page_config(
        page_title="BTC Price Predictor",
        page_icon="💰",
        layout="centered",
    )

    st.title("💹 Bitcoin (BTC) Close Price Predictor")
    st.markdown(
        """
        This app uses a trained **Random Forest Regression Model** to predict 
        the **BTC closing price** based on selected cryptocurrency indicators.
        """
    )

    st.sidebar.header("🔧 Input Parameters")

    # Collecting user input
    usdt_close = st.sidebar.number_input("USDT Close Price", min_value=0.0, step=0.01, format="%.2f")
    usdt_volume = st.sidebar.number_input("USDT Volume", min_value=0.0, step=0.01, format="%.2f")
    bnb_close = st.sidebar.number_input("BNB Close Price", min_value=0.0, step=0.01, format="%.2f")
    bnb_volume = st.sidebar.number_input("BNB Volume", min_value=0.0, step=0.01, format="%.2f")

    # Convert inputs into a DataFrame
    input_data = pd.DataFrame({
        "USDT_Close": [usdt_close],
        "USDT_Volume": [usdt_volume],
        "BNB_Close": [bnb_close],
        "BNB_Volume": [bnb_volume]
    })

    # Load the model
    model = load_model()

    # Predict Button
    st.markdown("---")
    if st.button("🚀 Predict BTC Close Price"):
        if model is not None:
            predicted_price = predict_btc_price(model, input_data)
            if predicted_price is not None:
                st.success(f"💰 **Predicted BTC Close Price:** ${predicted_price:,.2f}")
        else:
            st.error("Model not loaded. Please check your model file.")
    else:
        st.info("👈 Enter input values and click **Predict BTC Close Price** to begin.")


# ---------------------------
# Run the app
# ---------------------------
if __name__ == "__main__":
    main()
