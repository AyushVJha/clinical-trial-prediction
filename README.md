=====================================================================
CLINICAL TRIAL OUTCOME AND DROPOUT PREDICTION
=====================================================================

This project implements a multi-task machine learning system designed
to predict two critical outcomes in clinical trials:

1. Treatment Response
2. Dropout Risk

The solution is built for research and decision-support use cases in
clinical trial operations, patient selection, and resource planning.
It incorporates interpretable gradient-boosted models supported by
SHAP-based explanations.

=====================================================================
KEY PERFORMANCE RESULTS
=====================================================================

Treatment Response Prediction
- AUC-ROC: 83.2%
- F1-Score: 76%

Dropout Risk Prediction
- AUC-ROC: 81.1%
- F1-Score: 65%

Dataset
- Synthetic Type-2 Diabetes dataset with 10,000 patient profiles

Feature Set
- 22 engineered variables capturing demographics, clinical metrics,
  adherence history, distance-to-clinic, comorbidities, and
  behavioural indicators

=====================================================================
SYSTEM OVERVIEW
=====================================================================

Model Architecture
- Multi-task XGBoost system
- Independent models for response and dropout prediction
- Class-balanced losses to address label imbalance

Interpretability
- SHAP used for both global and individual-level feature importance
- Provides transparent insights for clinical research teams

Operational Insights
- Distance to clinic identified as a primary dropout driver
- Dropout risk increases significantly for older patients living
  beyond 35 km from the trial site
- Prior trial experience reduces dropout probability

=====================================================================
PROJECT STRUCTURE
=====================================================================

clinical-trial-prediction/
  src/
    data_generator.py       (Synthetic data creation)
    model_trainer.py        (Training pipeline)
    inference.py            (Prediction utilities)
  demo/
    app.py                  (Interactive web demo)
  requirements.txt

=====================================================================
SETUP AND USAGE
=====================================================================

1. Install dependencies
   pip install -r requirements.txt

2. Generate dataset
   cd src
   python data_generator.py

3. Train the models
   python model_trainer.py

4. Run inference on new samples
   python inference.py

5. Launch the interactive demo
   cd ../demo
   python app.py

=====================================================================
TECHNOLOGIES USED
=====================================================================

- XGBoost
- scikit-learn
- SHAP
- pandas
- Gradio (interactive demo)
- Python 3.9+

=====================================================================
LICENSE
=====================================================================

This project is released under the MIT License.
