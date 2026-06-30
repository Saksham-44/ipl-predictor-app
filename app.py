import streamlit as st
import pickle
import numpy as np

# Load model and encoders
model_xg = pickle.load(open('model_xg.pkl', 'rb'))
le_team1 = pickle.load(open('le_team1.pkl', 'rb'))
le_team2 = pickle.load(open('le_team2.pkl', 'rb'))
le_toss_winner = pickle.load(open('le_toss_winner.pkl', 'rb'))
le_toss_decision = pickle.load(open('le_toss_decision.pkl', 'rb'))
le_venue = pickle.load(open('le_venue.pkl', 'rb'))
le_winner = pickle.load(open('le_winner.pkl', 'rb'))

st.title("🏏 IPL Match Winner Predictor")

team1 = st.selectbox("Team 1", le_team1.classes_)
team2 = st.selectbox("Team 2", le_team2.classes_)
toss_winner = st.selectbox("Toss Winner", le_toss_winner.classes_)
toss_decision = st.selectbox("Toss Decision", le_toss_decision.classes_)
venue = st.selectbox("Venue", le_venue.classes_)

if st.button("Predict Winner"):
    t1 = le_team1.transform([team1])
    t2 = le_team2.transform([team2])
    t_w = le_toss_winner.transform([toss_winner])
    t_d = le_toss_decision.transform([toss_decision])
    t_v = le_venue.transform([venue])
    
    result = model_xg.predict([[t1[0], t2[0], t_w[0], t_d[0], t_v[0]]])
    winner = le_winner.inverse_transform(result)
    
    st.success(f"Predicted Winner: {winner[0]}")