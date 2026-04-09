import streamlit as st
import pandas as pd 
from tensorflow.keras.models import load_model
import pickle

with open('preprocessing.pkl', 'rb') as f:
    preprocessing = pickle.load(f)

ann_model = load_model('ann_model.keras')
df = pd.read_csv('ecommerce_customer_churn_dataset.csv')
 
st.title('E-commerce Customer Churn Prediction')

st.image("https://www.rulex.ai/wp-content/uploads/2022/10/predicting-customer-churn-machinelearning.png")

col1, col2 = st.columns(2)

with col1:
    Age = st.number_input('Age', min_value=18, max_value=100, value=30)
    Gender = st.selectbox('Gender', ['Male', 'Female'])
    Membership_Years = st.number_input('Membership Years', min_value=0.0, max_value=15.0, step=0.1,value=1.0)
    Login_Frequency = st.number_input('Login Frequency', min_value=0.0, max_value=50.0,step=0.1, value=1.0)
    Session_Duration_Avg = st.number_input('Average Session Duration (minutes)', min_value=0.0, max_value=120.0,step=0.1, value=10.0)
    Pages_Per_Session = st.number_input('Pages Per Session', min_value=0.0, max_value=30.0, value=5.0)
    Cart_Abandonment_Rate = st.number_input('Cart Abandonment Rate (%)', min_value=0.0, max_value=100.0, step=0.1,value=20.0)
    Wishlist_Items = st.number_input('Wishlist Items', min_value=0, max_value=30, value=5)
    Total_Purchases = st.number_input('Total Purchases', min_value=0, max_value=150, value=10)
    

with col2:
    Average_Order_Value =  st.number_input('Average Order Value ($)', min_value=0.0, max_value=1000.0, step=0.1,value=50.0)
    Days_Since_Last_Purchase = st.number_input('Days Since Last Purchase', min_value=0, max_value=365, value=30)
    Discount_Usage_Rate = st.number_input('Discount Usage Rate (%)', min_value=0.0, max_value=100.0, step=0.1,value=10.0)
    Returns_Rate = st.number_input('Returns Rate (%)', min_value=0.0, max_value=100.0,step=0.1, value=5.0)
    Email_Open_Rate = st.number_input('Email Open Rate (%)', min_value=0.0, max_value=100.0, step=0.1,value=25.0)
    Customer_Service_Calls = st.number_input('Customer Service Calls', min_value=0, max_value=20, value=1)
    Mobile_App_Usage = st.number_input('Mobile App Usage (minutes/day)', min_value=0.0, max_value=100.0,step=0.1, value=30.0)
    Payment_Method_Diversity = st.number_input('Payment Method Diversity', min_value=0, max_value=5, value=2)
    Lifetime_Value = st.number_input('Customer Lifetime Value ($)', min_value=0.0, max_value=5000.0,step=0.1, value=500.0)
    
    


def predict_churn(input_data):
    data = preprocessing.transform(input_data)   
    prob = ann_model.predict(data)[0][0]
    return prob


if st.button('Predict Churn Probability'):

    input_data = pd.DataFrame({
        'Age': [Age],
        'Gender': [Gender],
        'Membership_Years': [Membership_Years],
        'Login_Frequency': [Login_Frequency],
        'Session_Duration_Avg': [Session_Duration_Avg],
        'Pages_Per_Session': [Pages_Per_Session],
        'Cart_Abandonment_Rate': [Cart_Abandonment_Rate],
        'Wishlist_Items': [Wishlist_Items],
        'Total_Purchases': [Total_Purchases],
        'Average_Order_Value': [Average_Order_Value],
        'Days_Since_Last_Purchase': [Days_Since_Last_Purchase],
        'Discount_Usage_Rate': [Discount_Usage_Rate],
        'Returns_Rate': [Returns_Rate],
        'Email_Open_Rate': [Email_Open_Rate],
        'Customer_Service_Calls': [Customer_Service_Calls],
        
        'Mobile_App_Usage': [Mobile_App_Usage],
        'Payment_Method_Diversity': [Payment_Method_Diversity],
        'Lifetime_Value': [Lifetime_Value]

        
    })

    results = predict_churn(input_data)

    if results >= 0.3:
        st.error(f' Customer is likely to churn (Probability: {results:.2f})')
    else:
        st.success(f' Customer is unlikely to churn (Probability: {results:.2f})')

    st.progress(int(results * 100))