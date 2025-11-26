"""
Inference pipeline for clinical trial prediction with SHAP explanations
"""

import pandas as pd
import numpy as np
import joblib
import shap
import json

class ClinicalTrialPredictor:
    def __init__(self, model_dir='../models'):
        print("Loading models...")
        self.response_model = joblib.load(f'{model_dir}/response_model.pkl')
        self.dropout_model = joblib.load(f'{model_dir}/dropout_model.pkl')
        
        # Load metadata
        with open(f'{model_dir}/model_metadata.json', 'r') as f:
            self.metadata = json.load(f)
        
        self.feature_names = self.metadata['feature_names']
        
        # Initialize SHAP explainers
        self.response_explainer = shap.TreeExplainer(self.response_model)
        self.dropout_explainer = shap.TreeExplainer(self.dropout_model)
        
        print("Models loaded successfully!")
    
    def prepare_input(self, patient_data):
        """Prepare patient data for prediction"""
        # Encode categorical variables
        gender_map = {'M': 0, 'F': 1}
        ethnicity_map = {'White': 0, 'Black': 1, 'Hispanic': 2, 'Asian': 3, 'Other': 4}
        insurance_map = {'Private': 0, 'Medicare': 1, 'Medicaid': 2, 'Uninsured': 3}
        education_map = {'High School': 0, 'Some College': 1, 'Bachelor': 2, 'Graduate': 3}
        
        # Create feature dict
        features = {
            'age': patient_data['age'],
            'gender': gender_map[patient_data['gender']],
            'ethnicity': ethnicity_map[patient_data['ethnicity']],
            'bmi': patient_data['bmi'],
            'hba1c_baseline': patient_data['hba1c'],
            'sbp_baseline': patient_data['sbp'],
            'hypertension': int(patient_data['hypertension']),
            'chronic_kidney_disease': int(patient_data['ckd']),
            'cardiovascular_disease': int(patient_data['cvd']),
            'num_medications': patient_data['num_medications'],
            'distance_to_clinic_km': patient_data['distance'],
            'insurance_type': insurance_map[patient_data['insurance']],
            'employed': int(patient_data['employed']),
            'education': education_map[patient_data['education']],
            'prior_trial_participation': int(patient_data['prior_trial']),
            'visit_frequency_weeks': patient_data['visit_frequency'],
            'trial_duration_months': patient_data['trial_duration'],
            'age_x_hba1c': patient_data['age'] * patient_data['hba1c'],
            'bmi_category': 0 if patient_data['bmi'] < 25 else (1 if patient_data['bmi'] < 30 else (2 if patient_data['bmi'] < 35 else 3)),
            'distance_category': 0 if patient_data['distance'] < 10 else (1 if patient_data['distance'] < 25 else (2 if patient_data['distance'] < 50 else 3)),
            'high_risk_ckd_htn': int(patient_data['ckd'] and patient_data['hypertension']),
            'polypharmacy': int(patient_data['num_medications'] > 5)
        }
        
        # Create DataFrame with correct feature order
        df = pd.DataFrame([features])[self.feature_names]
        
        return df
    
    def predict(self, patient_data):
        """Make predictions with SHAP explanations"""
        # Prepare features
        X = self.prepare_input(patient_data)
        
        # Response prediction
        response_prob = self.response_model.predict_proba(X)[0][1]
        response_shap = self.response_explainer.shap_values(X)[0]
        
        # Dropout prediction
        dropout_prob = self.dropout_model.predict_proba(X)[0][1]
        dropout_shap = self.dropout_explainer.shap_values(X)[0]
        
        # Get top SHAP features
        response_shap_features = self._get_top_shap_features(response_shap, X)
        dropout_shap_features = self._get_top_shap_features(dropout_shap, X)
        
        # Generate recommendations
        recommendations = self._generate_recommendations(
            patient_data, response_prob, dropout_prob, dropout_shap_features
        )
        
        return {
            'response_probability': response_prob,
            'dropout_probability': dropout_prob,
            'response_shap': response_shap_features,
            'dropout_shap': dropout_shap_features,
            'recommendations': recommendations
        }
    
    def _get_top_shap_features(self, shap_values, X, top_n=5):
        """Get top contributing features"""
        feature_importance = []
        
        for i, (feature, value) in enumerate(zip(self.feature_names, X.values[0])):
            feature_importance.append({
                'feature': feature,
                'value': value,
                'shap_value': shap_values[i],
                'contribution': abs(shap_values[i])
            })
        
        # Sort by absolute contribution
        feature_importance.sort(key=lambda x: x['contribution'], reverse=True)
        
        return feature_importance[:top_n]
    
    def _generate_recommendations(self, patient_data, response_prob, dropout_prob, dropout_shap):
        """Generate actionable recommendations"""
        recommendations = []
        
        # Response-based recommendations
        if response_prob < 0.3:
            recommendations.append({
                'type': 'warning',
                'message': ' Low treatment response probability. Consider alternative therapies or closer monitoring.'
            })
        elif response_prob > 0.7:
            recommendations.append({
                'type': 'success',
                'message': ' High treatment response probability. Good candidate for enrollment.'
            })
        
        # Dropout-based recommendations
        if dropout_prob > 0.5:
            recommendations.append({
                'type': 'warning',
                'message': ' High dropout risk. Intervention strongly recommended.'
            })
            
            # Specific interventions based on SHAP
            top_risk_feature = dropout_shap[0]['feature']
            
            if 'distance' in top_risk_feature and patient_data['distance'] > 25:
                recommendations.append({
                    'type': 'intervention',
                    'message': f' Provide transportation assistance. Distance ({patient_data["distance"]:.1f}km) is the primary dropout risk factor.'
                })
            
            if patient_data['num_medications'] > 5:
                recommendations.append({
                    'type': 'intervention',
                    'message': f' High medication burden ({patient_data["num_medications"]} medications). Consider medication management support.'
                })
            
            if patient_data['insurance'] == 'Uninsured':
                recommendations.append({
                    'type': 'intervention',
                    'message': ' Uninsured patient. Provide financial counseling and coverage assistance.'
                })
        
        elif dropout_prob < 0.2:
            recommendations.append({
                'type': 'success',
                'message': ' Low dropout risk. Patient likely to complete trial.'
            })
        
        # Prior trial experience
        if not patient_data['prior_trial']:
            recommendations.append({
                'type': 'info',
                'message': ' First-time trial participant. Provide comprehensive orientation and set expectations.'
            })
        
        return recommendations

if __name__ == "__main__":
    # Test the predictor
    predictor = ClinicalTrialPredictor()
    
    # Example patient
    test_patient = {
        'age': 58,
        'gender': 'M',
        'ethnicity': 'White',
        'bmi': 32,
        'hba1c': 8.5,
        'sbp': 140,
        'hypertension': True,
        'ckd': False,
        'cvd': False,
        'num_medications': 4,
        'distance': 35,
        'insurance': 'Private',
        'employed': True,
        'education': 'Bachelor',
        'prior_trial': False,
        'visit_frequency': 4,
        'trial_duration': 24
    }
    
    result = predictor.predict(test_patient)
    
    print("\n" + "="*60)
    print("PREDICTION RESULTS")
    print("="*60)
    print(f"\nTreatment Response Probability: {result['response_probability']:.1%}")
    print(f"Dropout Probability: {result['dropout_probability']:.1%}")
    
    print("\nTop Response Factors:")
    for feat in result['response_shap']:
        direction = "increases" if feat['shap_value'] > 0 else "decreases"
        print(f"  {feat['feature']}: {direction} response by {abs(feat['shap_value']):.3f}")
    
    print("\nTop Dropout Factors:")
    for feat in result['dropout_shap']:
        direction = "increases" if feat['shap_value'] > 0 else "decreases"
        print(f"  {feat['feature']}: {direction} dropout by {abs(feat['shap_value']):.3f}")
    
    print("\nRecommendations:")
    for rec in result['recommendations']:
        print(f"  {rec['message']}")