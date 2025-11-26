"""
Generate realistic synthetic patient data for clinical trial prediction
Simulates 10,000 Type 2 Diabetes patients with realistic correlations
"""

import numpy as np
import pandas as pd
from scipy import stats
import json

class PatientDataGenerator:
    def __init__(self, n_patients=10000, random_seed=42):
        self.n_patients = n_patients
        np.random.seed(random_seed)
        
    def generate_patient_cohort(self):
        """Generate realistic synthetic patient data with stronger patterns"""
        print(f"Generating {self.n_patients} synthetic patients...")
        
        # Demographics
        age = np.random.normal(55, 12, self.n_patients).clip(18, 80)
        gender = np.random.choice(['M', 'F'], self.n_patients, p=[0.52, 0.48])
        ethnicity = np.random.choice(
            ['White', 'Black', 'Hispanic', 'Asian', 'Other'],
            self.n_patients,
            p=[0.60, 0.13, 0.18, 0.06, 0.03]
        )
        
        # Clinical variables (Type 2 Diabetes patients)
        # HbA1c: higher for older patients
        hba1c_base = 6.5 + (age - 18) / 62 * 2.5
        hba1c = hba1c_base + np.random.normal(0, 1.0, self.n_patients)
        hba1c = hba1c.clip(6.5, 14)
        
        # BMI
        bmi = 28 + (age - 18) / 62 * 4 + np.random.normal(0, 4, self.n_patients)
        bmi = bmi.clip(18, 50)
        
        # Blood pressure
        sbp = 120 + (age - 18) / 2 + (bmi - 25) / 2 + np.random.normal(0, 10, self.n_patients)
        sbp = sbp.clip(90, 200)
        
        # Comorbidities
        prob_hypertension = 1 / (1 + np.exp(-(age - 50)/8 + (sbp - 130)/15))
        hypertension = np.random.binomial(1, prob_hypertension)
        
        prob_ckd = 1 / (1 + np.exp(-(age - 60)/8 + (hba1c - 9)/2))
        chronic_kidney_disease = np.random.binomial(1, prob_ckd)
        
        prob_cvd = 1 / (1 + np.exp(-(age - 55)/10 + (sbp - 140)/20))
        cardiovascular_disease = np.random.binomial(1, prob_cvd)
        
        # Medications
        num_medications = np.random.poisson(3, self.n_patients).clip(0, 15)
        
        # Social determinants
        distance_to_clinic = np.random.exponential(15, self.n_patients)
        
        insurance_type = np.random.choice(
            ['Private', 'Medicare', 'Medicaid', 'Uninsured'],
            self.n_patients,
            p=[0.50, 0.25, 0.15, 0.10]
        )
        
        # Employment
        prob_employed = 1 / (1 + np.exp((age - 55)/5))
        employed = np.random.binomial(1, prob_employed)
        
        # Education
        education = np.random.choice(
            ['High School', 'Some College', 'Bachelor', 'Graduate'],
            self.n_patients,
            p=[0.30, 0.35, 0.25, 0.10]
        )
        
        # Trial features
        prior_trial_participation = np.random.binomial(1, 0.15, self.n_patients)
        visit_frequency_weeks = np.random.choice([2, 4, 8, 12], self.n_patients, p=[0.2, 0.4, 0.3, 0.1])
        trial_duration_months = np.random.choice([6, 12, 24, 36], self.n_patients, p=[0.1, 0.3, 0.4, 0.2])
        
        print("Generating outcomes with stronger patterns...")
        
        # OUTCOME 1: Treatment Response (STRONGER PATTERNS)
        # OUTCOME 1: Treatment Response (EVEN STRONGER)
        response_logit = (
            -0.3 +  # Base
            -1.8 * ((hba1c - 7) / 5) +  # VERY STRONG: Severe disease
            1.2 * (age < 60).astype(int) +  # STRONG: Age matters
            -1.5 * chronic_kidney_disease +  # VERY STRONG: CKD
            1.5 * prior_trial_participation +  # VERY STRONG: Experience
            -1.0 * (num_medications > 8).astype(int) +  # Polypharmacy
            0.8 * (education == 'Bachelor').astype(int) +
            1.0 * (education == 'Graduate').astype(int) +
            -0.8 * (bmi > 35).astype(int) +
            0.7 * (insurance_type == 'Private').astype(int) +
            -0.6 * cardiovascular_disease +  # CVD hurts too
            0.5 * employed +  # Employed = better adherence
            np.random.normal(0, 0.2, self.n_patients)  # Even less noise
        )
        
        response_prob = 1 / (1 + np.exp(-response_logit))
        treatment_response = np.random.binomial(1, response_prob)
        
        # OUTCOME 2: Dropout (STRONGER PATTERNS)
        dropout_logit = (
            -2.0 +  # Base
            1.5 * (distance_to_clinic / 20) +  # VERY STRONG: Distance matters a lot
            1.0 * (num_medications > 5).astype(int) +  # STRONG: Medication burden
            -1.2 * prior_trial_participation +  # STRONG: Experience prevents dropout
            1.0 * (insurance_type == 'Uninsured').astype(int) +  # STRONG
            0.7 * (insurance_type == 'Medicaid').astype(int) +
            -0.8 * employed +  # Employment helps
            0.8 * (visit_frequency_weeks == 2).astype(int) +  # Frequent visits = burden
            -0.6 * (age > 65).astype(int) +  # Retirees more available
            0.6 * (trial_duration_months > 24).astype(int) +  # Long trials harder
            # STRONG Interaction: distance matters MORE for elderly
            1.0 * (age > 65).astype(int) * (distance_to_clinic / 20) +
            np.random.normal(0, 0.25, self.n_patients)  # Less noise
        )
        
        dropout_prob = 1 / (1 + np.exp(-dropout_logit))
        dropped_out = np.random.binomial(1, dropout_prob)
        
        # Time to dropout
        dropout_time_months = np.zeros(self.n_patients)
        
        for i in range(self.n_patients):
            if dropped_out[i] == 1:
                dropout_time_months[i] = np.random.uniform(1, trial_duration_months[i] - 1)
            else:
                dropout_time_months[i] = trial_duration_months[i]
        
        # Create DataFrame
        df = pd.DataFrame({
            'patient_id': [f'P{i:05d}' for i in range(self.n_patients)],
            'age': age.round(1),
            'gender': gender,
            'ethnicity': ethnicity,
            'bmi': bmi.round(1),
            'hba1c_baseline': hba1c.round(2),
            'sbp_baseline': sbp.round(0),
            'hypertension': hypertension,
            'chronic_kidney_disease': chronic_kidney_disease,
            'cardiovascular_disease': cardiovascular_disease,
            'num_medications': num_medications,
            'distance_to_clinic_km': distance_to_clinic.round(1),
            'insurance_type': insurance_type,
            'employed': employed,
            'education': education,
            'prior_trial_participation': prior_trial_participation,
            'visit_frequency_weeks': visit_frequency_weeks,
            'trial_duration_months': trial_duration_months,
            'treatment_response': treatment_response,
            'dropped_out': dropped_out,
            'time_to_event_months': dropout_time_months.round(1)
        })
        
        return df
    
    def save_data(self, df, output_path='../data/patient_data.csv'):
        """Save generated data"""
        df.to_csv(output_path, index=False)
        print(f"\nData saved to {output_path}")
        
        # Print statistics
        print("\n" + "="*50)
        print("DATASET STATISTICS")
        print("="*50)
        print(f"\nTotal patients: {len(df)}")
        print(f"\nOutcome Distribution:")
        print(f"  Treatment Response Rate: {df['treatment_response'].mean():.2%}")
        print(f"  Dropout Rate: {df['dropped_out'].mean():.2%}")
        print(f"\nMedian time to dropout: {df[df['dropped_out']==1]['time_to_event_months'].median():.1f} months")
        
        print(f"\nBaseline Characteristics:")
        print(f"  Mean Age: {df['age'].mean():.1f} ± {df['age'].std():.1f} years")
        print(f"  Mean HbA1c: {df['hba1c_baseline'].mean():.2f} ± {df['hba1c_baseline'].std():.2f}%")
        print(f"  Mean BMI: {df['bmi'].mean():.1f} ± {df['bmi'].std():.1f}")
        print(f"  Median Distance: {df['distance_to_clinic_km'].median():.1f} km")
        
        print(f"\nComorbidities:")
        print(f"  Hypertension: {df['hypertension'].mean():.1%}")
        print(f"  CKD: {df['chronic_kidney_disease'].mean():.1%}")
        print(f"  CVD: {df['cardiovascular_disease'].mean():.1%}")

if __name__ == "__main__":
    # Generate data
    generator = PatientDataGenerator(n_patients=10000)
    df = generator.generate_patient_cohort()
    generator.save_data(df)
    
    # Show sample
    print("\n" + "="*50)
    print("SAMPLE PATIENTS")
    print("="*50)
    print(df.head(10))