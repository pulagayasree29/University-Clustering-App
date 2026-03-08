
import streamlit as st
import pandas as pd
import pickle, joblib

processed1 = joblib.load('processed1')
model = pickle.load(open('clust_UNIV.pkl', 'rb'))

st.title("University Clustering App")

file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx"])

if file:
    try:
        data = pd.read_csv(file)
    except:
        data = pd.read_excel(file)

    # 🔹 Columns used during training (MUST MATCH)
    num_cols = [
        'UnivID', 'SAT', 'Top10', 'Accept',
        'SFRatio', 'Expenses', 'GradRate'
    ]

    # 🔹 Transform using SAME columns
    clean_data = processed1.transform(data[num_cols])

    # 🔹 Predict clusters
    data['cluster_id'] = model.predict(clean_data)

    # 🔹 Optional: hide UnivID from display
    st.dataframe(data.drop(columns=['UnivID']))