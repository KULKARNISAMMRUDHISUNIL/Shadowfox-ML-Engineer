"""
Streamlit app: approximate used-car selling price.
Run:  streamlit run app.py      (after `python train.py` has created model.joblib)
"""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


bundle = load_model()
model, metrics = bundle["pipeline"], bundle["metrics"]

st.title("🚗 Used Car Price Predictor")
st.caption("Enter your car's details to get an approximate selling price. "
           "Prices are in lakhs of rupees (1 lakh = ₹1,00,000).")

col1, col2 = st.columns(2)
with col1:
    present_price = st.number_input("Current showroom price (lakhs)", 0.3, 100.0, 7.0, 0.1)
    kms_driven = st.number_input("Kilometers driven", 0, 500_000, 30_000, 1_000)
    years = st.slider("Years of service (car age)", 0, 20, 4)
    owner = st.selectbox("Number of previous owners", [0, 1, 2, 3])
with col2:
    fuel = st.selectbox("Fuel type", ["Petrol", "Diesel", "CNG"])
    seller = st.radio("Seller type", ["Dealer", "Individual"], horizontal=True)
    transmission = st.radio("Transmission", ["Manual", "Automatic"], horizontal=True)

if st.button("Estimate price", type="primary", use_container_width=True):
    row = pd.DataFrame([{
        "Present_Price": present_price, "Kms_Driven": kms_driven,
        "Years_Of_Service": years, "Owner": owner,
        "Fuel_Type": fuel, "Seller_Type": seller, "Transmission": transmission,
    }])[bundle["features"]]
    price = max(float(model.predict(row)[0]), 0.0)
    price = min(price, present_price)  # a used car shouldn't cost more than a new one
    mae = metrics["cv_mae"]

    st.success(f"### Estimated selling price: ₹ {price:.2f} lakhs  (≈ ₹{price * 1e5:,.0f})")
    st.write(f"Typical range: **₹ {max(price - mae, 0):.2f} – {price + mae:.2f} lakhs** "
             f"(± average model error)")
    st.progress(min(price / present_price, 1.0),
                text=f"Retains about {price / present_price:.0%} of its showroom price")

with st.expander("About the model"):
    st.write(f"**Model:** {metrics['model']} trained on log price.")
    st.write(f"Cross-validated R² = {metrics['cv_r2']:.3f}, "
             f"mean absolute error = {metrics['cv_mae']:.2f} lakhs. "
             f"Hold-out test R² = {metrics['test_r2']:.3f}.")
    st.caption("Trained on ~300 listings (mostly Maruti, Toyota, Hyundai, Honda cars and "
               "two-wheelers, 2003–2018). Estimates are least reliable for luxury cars, "
               "very old vehicles and CNG cars, which are rare in the data.")
