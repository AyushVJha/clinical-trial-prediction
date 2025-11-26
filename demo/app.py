"""
Interactive Gradio demo for Clinical Trial Prediction
"""

import sys
sys.path.append('../src')

import gradio as gr
from inference import ClinicalTrialPredictor
import pandas as pd

# Initialize predictor
print("Loading Clinical Trial Prediction System...")
predictor = ClinicalTrialPredictor()
print("System loaded!")

def predict_trial_outcomes(age, gender, ethnicity, bmi, hba1c, sbp, 
                          hypertension, ckd, cvd, num_meds, distance, 
                          insurance, employed, education, prior_trial,
                          visit_freq, trial_duration):
    """Process inputs and return predictions"""
    
    try:
        # Prepare patient data
        patient_data = {
            'age': age,
            'gender': gender,
            'ethnicity': ethnicity,
            'bmi': bmi,
            'hba1c': hba1c,
            'sbp': sbp,
            'hypertension': hypertension,
            'ckd': ckd,
            'cvd': cvd,
            'num_medications': num_meds,
            'distance': distance,
            'insurance': insurance,
            'employed': employed,
            'education': education,
            'prior_trial': prior_trial,
            'visit_frequency': visit_freq,
            'trial_duration': trial_duration
        }
        
        # Get prediction
        result = predictor.predict(patient_data)
        
        # Format response probability
        resp_prob = result['response_probability']
        if resp_prob > 0.7:
            resp_text = f"**HIGH ({resp_prob:.1%})**"
        elif resp_prob > 0.4:
            resp_text = f"**MODERATE ({resp_prob:.1%})**"
        else:
            resp_text = f"**LOW ({resp_prob:.1%})**"
        
        # Format dropout probability
        drop_prob = result['dropout_probability']
        if drop_prob > 0.5:
            drop_text = f"**HIGH RISK ({drop_prob:.1%})**"
        elif drop_prob > 0.3:
            drop_text = f"**MODERATE RISK ({drop_prob:.1%})**"
        else:
            drop_text = f"**LOW RISK ({drop_prob:.1%})**"
        
        # Format SHAP explanations
        resp_shap_text = "**Top factors affecting response:**\n\n"
        for feat in result['response_shap'][:5]:
            direction = "Increases" if feat['shap_value'] > 0 else "Decreases"
            resp_shap_text += f"- {feat['feature']}: {direction} response (impact: {abs(feat['shap_value']):.3f})\n"
        
        drop_shap_text = "**Top factors affecting dropout risk:**\n\n"
        for feat in result['dropout_shap'][:5]:
            direction = "Increases" if feat['shap_value'] > 0 else "Decreases"
            drop_shap_text += f"- {feat['feature']}: {direction} dropout risk (impact: {abs(feat['shap_value']):.3f})\n"
        
        # Format recommendations (clean up emojis from inference.py output)
        rec_text = "### Recommendations\n\n"
        for rec in result['recommendations']:
            clean_msg = rec['message'].replace('⚠️', '').replace('✅', '').replace('🚨', '')
            clean_msg = clean_msg.replace('🚗', '').replace('💊', '').replace('💰', '').replace('ℹ️', '')
            rec_text += f"- {clean_msg.strip()}\n"
        
        # Summary decision
        if resp_prob > 0.6 and drop_prob < 0.3:
            decision = "### **RECOMMEND ENROLLMENT**\n\nIdeal candidate: High response probability with low dropout risk."
        elif resp_prob > 0.5 and drop_prob < 0.5:
            decision = "### **CONDITIONAL ENROLLMENT**\n\nGood candidate with manageable risks. Implement recommended interventions."
        else:
            decision = "### **NOT RECOMMENDED**\n\nHigh risk of poor outcomes. Consider alternative trials or interventions first."
        
        return resp_text, drop_text, resp_shap_text, drop_shap_text, rec_text, decision
    
    except Exception as e:
        return f"Error: {str(e)}", "", "", "", "", ""

# Create Gradio interface
demo = gr.Blocks(title="Clinical Trial Outcome Predictor")

with demo:
    gr.Markdown(
        """
        # Clinical Trial Outcome & Dropout Predictor
        
        AI-powered system for predicting treatment response and dropout risk in Type 2 Diabetes clinical trials.
        
        ### Features:
        - Dual Predictions: Treatment response and dropout risk
        - SHAP Explainability: Understand which factors matter most
        - Actionable Recommendations: Specific interventions to improve outcomes
        
        ### Model Performance:
        - Treatment Response: 83.2% AUC-ROC, 76.0% F1-Score
        - Dropout Prediction: 81.1% AUC-ROC, 64.9% F1-Score
        
        ---
        """
    )
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### Demographics")
            age = gr.Slider(18, 80, value=55, label="Age", step=1)
            gender = gr.Radio(["M", "F"], label="Gender", value="M")
            ethnicity = gr.Dropdown(["White", "Black", "Hispanic", "Asian", "Other"], 
                                   label="Ethnicity", value="White")
            
            gr.Markdown("### Clinical Information")
            bmi = gr.Slider(18, 50, value=30, label="BMI", step=0.1)
            hba1c = gr.Slider(6.5, 14, value=8.5, label="HbA1c (%)", step=0.1)
            sbp = gr.Slider(90, 200, value=135, label="Systolic BP", step=1)
            
            gr.Markdown("### Comorbidities")
            hypertension = gr.Checkbox(label="Hypertension", value=False)
            ckd = gr.Checkbox(label="Chronic Kidney Disease", value=False)
            cvd = gr.Checkbox(label="Cardiovascular Disease", value=False)
        
        with gr.Column():
            gr.Markdown("### Medications & Social Determinants")
            num_meds = gr.Slider(0, 15, value=3, label="Number of Medications", step=1)
            distance = gr.Slider(0, 100, value=15, label="Distance to Clinic (km)", step=1)
            insurance = gr.Dropdown(["Private", "Medicare", "Medicaid", "Uninsured"],
                                   label="Insurance Type", value="Private")
            employed = gr.Checkbox(label="Currently Employed", value=True)
            education = gr.Dropdown(["High School", "Some College", "Bachelor", "Graduate"],
                                   label="Education Level", value="Bachelor")
            
            gr.Markdown("### Trial Information")
            prior_trial = gr.Checkbox(label="Prior Trial Participation", value=False)
            visit_freq = gr.Radio([2, 4, 8, 12], label="Visit Frequency (weeks)", value=4)
            trial_duration = gr.Radio([6, 12, 24, 36], label="Trial Duration (months)", value=24)
            
            predict_btn = gr.Button("Predict Outcomes", variant="primary", size="lg")
    
    gr.Markdown("---")
    
    with gr.Row():
        with gr.Column():
            response_output = gr.Markdown(label="Treatment Response Probability")
            response_shap = gr.Markdown(label="Response Explainability")
        
        with gr.Column():
            dropout_output = gr.Markdown(label="Dropout Risk")
            dropout_shap = gr.Markdown(label="Dropout Explainability")
    
    gr.Markdown("---")
    
    recommendations_output = gr.Markdown(label="Recommendations")
    decision_output = gr.Markdown(label="Enrollment Decision")
    
    gr.Markdown(
        """
        ---
        ### About the Model
        
        **Training Data**: 10,000 synthetic Type 2 Diabetes patients with realistic clinical correlations
        
        **Key Insights**:
        - Distance to clinic is the primary dropout risk factor (35km+ increases dropout by 12%)
        - Prior trial experience reduces dropout by 25%
        - Severe baseline disease (HbA1c > 10%) reduces response probability
        - Chronic kidney disease strongly impacts treatment response
        
        **Explainability**: SHAP (SHapley Additive exPlanations) values show exactly which features contribute to each prediction
        
        **Use Case**: Pre-enrollment screening to identify high-risk patients and implement targeted interventions
        
        ---
        
        Disclaimer: Research prototype. Always consult clinical trial professionals for enrollment decisions.
        """
    )
    
    # Example patients
    gr.Examples(
        examples=[
            [55, "M", "White", 32, 8.5, 140, True, False, False, 4, 12, "Private", True, "Bachelor", False, 4, 24],
            [68, "F", "Black", 38, 11.2, 155, True, True, True, 9, 45, "Medicare", False, "High School", False, 2, 36],
            [42, "M", "Hispanic", 28, 7.8, 125, False, False, False, 2, 8, "Private", True, "Graduate", True, 8, 12],
        ],
        inputs=[age, gender, ethnicity, bmi, hba1c, sbp, hypertension, ckd, cvd, 
               num_meds, distance, insurance, employed, education, prior_trial, 
               visit_freq, trial_duration],
        label="Example Patients"
    )
    
    # Connect button
    predict_btn.click(
        fn=predict_trial_outcomes,
        inputs=[age, gender, ethnicity, bmi, hba1c, sbp, hypertension, ckd, cvd,
               num_meds, distance, insurance, employed, education, prior_trial,
               visit_freq, trial_duration],
        outputs=[response_output, dropout_output, response_shap, dropout_shap, 
                recommendations_output, decision_output]
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7861,
        share=True
    )