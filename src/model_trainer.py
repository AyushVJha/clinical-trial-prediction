"""
Train XGBoost models for treatment response and dropout prediction
Includes full SHAP explainability
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import joblib
import json

class TrialPredictor:
    def __init__(self):
        self.response_model = None
        self.dropout_model = None
        self.feature_names = None
        self.categorical_features = None
        
    def load_data(self, data_path='../data/patient_data.csv'):
        """Load and prepare data"""
        print("Loading patient data...")
        df = pd.read_csv(data_path)
        
        print(f"Loaded {len(df)} patients")
        
        return df
    
    def prepare_features(self, df):
        """Prepare features for modeling"""
        print("\nPreparing features...")
        
        # Define feature columns
        self.categorical_features = ['gender', 'ethnicity', 'insurance_type', 'education']
        
        # Encode categorical variables
        df_encoded = df.copy()
        
        for col in self.categorical_features:
            df_encoded[col] = pd.Categorical(df_encoded[col]).codes
        
        # Feature engineering
        # Feature engineering
        df_encoded['age_x_hba1c'] = df_encoded['age'] * df_encoded['hba1c_baseline']
        
        # BMI categories (handle NaN)
        bmi_bins = pd.cut(df_encoded['bmi'], bins=[0, 25, 30, 35, 100], labels=False)
        df_encoded['bmi_category'] = bmi_bins.fillna(1).astype(int)  # Default to 1 if NaN
        
        # Distance categories (handle NaN)
        dist_bins = pd.cut(df_encoded['distance_to_clinic_km'], bins=[0, 10, 25, 50, 1000], labels=False)
        df_encoded['distance_category'] = dist_bins.fillna(1).astype(int)  # Default to 1 if NaN
        
        df_encoded['high_risk_ckd_htn'] = ((df_encoded['chronic_kidney_disease'] == 1) & 
                                            (df_encoded['hypertension'] == 1)).astype(int)
        df_encoded['polypharmacy'] = (df_encoded['num_medications'] > 5).astype(int)
        
        # Define feature columns for modeling
        feature_cols = [
            'age', 'gender', 'ethnicity', 'bmi', 'hba1c_baseline', 
            'sbp_baseline', 'hypertension', 'chronic_kidney_disease', 
            'cardiovascular_disease', 'num_medications',
            'distance_to_clinic_km', 'insurance_type', 'employed', 'education',
            'prior_trial_participation', 'visit_frequency_weeks', 'trial_duration_months',
            'age_x_hba1c', 'bmi_category', 'distance_category', 'high_risk_ckd_htn', 'polypharmacy'
        ]
        
        self.feature_names = feature_cols
        
        X = df_encoded[feature_cols]
        y_response = df_encoded['treatment_response']
        y_dropout = df_encoded['dropped_out']
        
        print(f"Features: {len(feature_cols)}")
        print(f"Samples: {len(X)}")
        
        return X, y_response, y_dropout
    
    def train_models(self, X, y_response, y_dropout, test_size=0.2):
        """Train both models with hyperparameter tuning"""
        print("\n" + "="*60)
        print("TRAINING MODELS")
        print("="*60)
        
        # Split data
        X_train, X_test, y_resp_train, y_resp_test, y_drop_train, y_drop_test = train_test_split(
            X, y_response, y_dropout, test_size=test_size, random_state=42, stratify=y_dropout
        )
        
        print(f"\nTrain size: {len(X_train)}")
        print(f"Test size: {len(X_test)}")
        
        # Train Response Model
        print("\n" + "-"*60)
        print("MODEL 1: TREATMENT RESPONSE PREDICTION")
        print("-"*60)
        
        # Calculate scale_pos_weight for imbalance
        scale_pos_weight_resp = (len(y_resp_train) - y_resp_train.sum()) / y_resp_train.sum()
        
        self.response_model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight_resp,
            random_state=42,
            eval_metric='logloss'
        )
        
        print("Training response model...")
        self.response_model.fit(
            X_train, y_resp_train,
            eval_set=[(X_test, y_resp_test)],
            verbose=False
        )
        
        # Evaluate response model
        y_resp_pred = self.response_model.predict(X_test)
        y_resp_pred_proba = self.response_model.predict_proba(X_test)[:, 1]
        
        resp_metrics = self.evaluate_model(y_resp_test, y_resp_pred, y_resp_pred_proba, "Response")
        
        # Train Dropout Model
        print("\n" + "-"*60)
        print("MODEL 2: DROPOUT PREDICTION")
        print("-"*60)
        
        scale_pos_weight_drop = (len(y_drop_train) - y_drop_train.sum()) / y_drop_train.sum()
        
        self.dropout_model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight_drop,
            random_state=42,
            eval_metric='logloss'
        )
        
        print("Training dropout model...")
        self.dropout_model.fit(
            X_train, y_drop_train,
            eval_set=[(X_test, y_drop_test)],
            verbose=False
        )
        
        # Evaluate dropout model
        y_drop_pred = self.dropout_model.predict(X_test)
        y_drop_pred_proba = self.dropout_model.predict_proba(X_test)[:, 1]
        
        drop_metrics = self.evaluate_model(y_drop_test, y_drop_pred, y_drop_pred_proba, "Dropout")
        
        return X_test, y_resp_test, y_drop_test, resp_metrics, drop_metrics
    
    def evaluate_model(self, y_true, y_pred, y_pred_proba, model_name):
        """Evaluate model performance"""
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average='binary'
        )
        acc = accuracy_score(y_true, y_pred)
        auc = roc_auc_score(y_true, y_pred_proba)
        
        print(f"\n{model_name} Model Results:")
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        print(f"  AUC-ROC:   {auc:.4f}")
        
        return {
            'accuracy': acc,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc_roc': auc
        }
    
    def generate_shap_explanations(self, X_test, output_dir='../results'):
        """Generate SHAP explanations"""
        print("\n" + "="*60)
        print("GENERATING SHAP EXPLANATIONS")
        print("="*60)
        
        # Response Model SHAP
        print("\nCalculating SHAP values for Response Model...")
        explainer_resp = shap.TreeExplainer(self.response_model)
        shap_values_resp = explainer_resp.shap_values(X_test)
        
        # Summary plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values_resp, X_test, feature_names=self.feature_names, show=False)
        plt.title('SHAP Summary: Treatment Response', fontsize=14, pad=20)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/shap_response_summary.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_dir}/shap_response_summary.png")
        
        # Feature importance
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values_resp, X_test, feature_names=self.feature_names, 
                         plot_type="bar", show=False)
        plt.title('Feature Importance: Treatment Response', fontsize=14, pad=20)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/shap_response_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_dir}/shap_response_importance.png")
        
        # Dropout Model SHAP
        print("\nCalculating SHAP values for Dropout Model...")
        explainer_drop = shap.TreeExplainer(self.dropout_model)
        shap_values_drop = explainer_drop.shap_values(X_test)
        
        # Summary plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values_drop, X_test, feature_names=self.feature_names, show=False)
        plt.title('SHAP Summary: Dropout Prediction', fontsize=14, pad=20)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/shap_dropout_summary.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_dir}/shap_dropout_summary.png")
        
        # Feature importance
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values_drop, X_test, feature_names=self.feature_names,
                         plot_type="bar", show=False)
        plt.title('Feature Importance: Dropout Prediction', fontsize=14, pad=20)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/shap_dropout_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_dir}/shap_dropout_importance.png")
        
        print("\nSHAP explanations generated!")
        
        return explainer_resp, explainer_drop
    
    def save_models(self, resp_metrics, drop_metrics, output_dir='../models'):
        """Save trained models"""
        print(f"\nSaving models to {output_dir}...")
        
        joblib.dump(self.response_model, f'{output_dir}/response_model.pkl')
        joblib.dump(self.dropout_model, f'{output_dir}/dropout_model.pkl')
        
        # Save feature names and metadata
        metadata = {
            'feature_names': self.feature_names,
            'categorical_features': self.categorical_features,
            'response_metrics': resp_metrics,
            'dropout_metrics': drop_metrics
        }
        
        with open(f'{output_dir}/model_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print("Models saved successfully!")

if __name__ == "__main__":
    # Initialize trainer
    trainer = TrialPredictor()
    
    # Load data
    df = trainer.load_data()
    
    # Prepare features
    X, y_response, y_dropout = trainer.prepare_features(df)
    
    # Train models
    X_test, y_resp_test, y_drop_test, resp_metrics, drop_metrics = trainer.train_models(
        X, y_response, y_dropout
    )
    
    # Generate SHAP explanations
    trainer.generate_shap_explanations(X_test)
    
    # Save models
    trainer.save_models(resp_metrics, drop_metrics)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print("\nNext steps:")
    print("1. Check ../results/ for SHAP visualizations")
    print("2. Check ../models/ for saved models")
    print("3. Run inference.py to test predictions")