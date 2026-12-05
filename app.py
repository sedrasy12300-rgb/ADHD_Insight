import streamlit as st
import joblib
import pandas as pd

model =joblib.load("adhd_model.pkl")

st.title("ADHD Prediction System ")
st.header("A Machine Learning-Based Tool for ADHD Risk Prediction")

st.header("Personal Information ")
col1, col2  = st.columns(2)
with col1 :
    
    AGE =st.selectbox("What is your age group ? ",["17-29 years","30-39 years","40-49 years","50-67 years"])
    
    
with col2 :
    
    SEX =st.selectbox("What is your sex?" ,["Female", "Male"])
   
st.header("Assessment Information")

col3,col4,col5 =st.columns(3)
with col3:
    
    WURS =st.number_input("What is your WURS questionnaire score? 5.0-88.0",min_value=5.0,max_value=88.0)
    st.caption("Measures ADHD-related symptoms during childhood, including inattention, hyperactivity, and impulsivity.")
with col4:
    
    ASRS=st.number_input("What is your ASRS questionnaire score? 6.0-68.0",min_value=6.0,max_value=68.0)
    st.caption("Measures ADHD-related symptoms in adults, including difficulty concentrating, forgetfulness, and hyperactivity.")
    
with col5 :
    
    MADRS=st.number_input(" What is your MADRS questionnaire score ? 0.0-37.0",min_value=0.0,max_value=37.0)
    st.caption("Measures the severity of depressive symptoms.")

col6,col7,col8 =st.columns(3)
with col6 :
    
    HADS_A=st.number_input("What is your HADS anxiety score? 0.0-20.0",min_value=0.0,max_value=20.0)
    st.caption("Measures the severity of anxiety symptoms.")
with col7 :
    
    HADS_D =st.number_input("What is your HADS depression score? 0.0-14.0",min_value=0.0,max_value=14.0)
    st.caption("Measures the severity of depressive symptoms.")
with col8 :

    CT=st.selectbox( "Cyclothymic Temperament  \n(CT) ",["Not present", "Present", "Unknown"])
    st.caption("Assesses cyclothymic temperament and mood instability.")

col9 ,col10,col11 =st.columns(3)
with col9 : 
    SUBSTANCE =st.selectbox("Substance-related assessment ?\n        ", ["Not present","Present","Unknown"])
    st.caption("Indicates the presence or absence of substance-related problems, based on clinical assessment.")
with col10 : 
    BIPOLAR =st.selectbox("Have you ever been diagnosed with bipolar disorder? ",["Yes","No"])
    st.caption("Indicates whether you have previously received a clinical diagnosis of bipolar disorder.")
with col11 :
    ANXIETY =st.selectbox("Have you ever been diagnosed with an anxiety disorder?",["Yes","No"])
    st.caption("Indicates whether you have previously received a clinical diagnosis of an anxiety disorder")


map_substance ={"Not present":0,"Present":1,"Unknown":9}
SUBSTANCE =map_substance[SUBSTANCE]




age_map ={"17-29 years":1,"30-39 years":2,"40-49 years":3,"50-67 years":4}
AGE=age_map[AGE]



map_bipolar={"Yes":1,"No":0}
BIPOLAR =map_bipolar[BIPOLAR]

map_anxiety ={"Yes":1,"No":0}
ANXIETY =map_anxiety[ANXIETY]

sex_map ={"Female":0,"Male":1}
SEX =sex_map[SEX]

ct_map = {"Not present": 0, "Present": 1, "Unknown": 9}
CT = ct_map[CT]



if st.button("Predict"):


    input_data=pd.DataFrame({
        "AGE":[AGE]
        ,"SEX":[SEX]
        ,"WURS":[WURS]
        ,"ASRS":[ASRS]
        ,"MADRS":[MADRS]
        ,"HADS_A":[HADS_A]
        ,"HADS_D":[HADS_D]
        ,"CT":[CT]
        ,"SUBSTANCE":[SUBSTANCE]
        ,"BIPOLAR":[BIPOLAR]
        ,"ANXIETY" :[ANXIETY]
    })

    prediction =model.predict(input_data)
    if prediction[0] ==1:
        st.warning("The model predicts ADHD.  ")
    else:
        st.success("The model predicts no ADHD.  ")


st.warning("""⚠️ Disclaimer:
 This tool is designed for educational and research purposes only.
 The prediction is not a medical diagnosis and should 
 not replace professional medical evaluation or advice.""")