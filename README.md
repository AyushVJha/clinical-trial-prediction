
```markdown
Clinical Trial Outcome and Dropout Prediction
=============================================

This project provides a machine learning framework for predicting treatment response and dropout risk in clinical trials.  
The system is built on XGBoost with SHAP-based interpretability.

Overview
--------

Two independent predictive models are implemented:

1. Treatment response prediction  
2. Dropout probability prediction

The approach is designed to support patient screening, risk management, and operational planning in clinical research.

Results
-------

- Treatment response AUC-ROC: 83.2%
- Treatment response F1-score: 76%
- Dropout risk AUC-ROC: 81.1%
- Dropout risk F1-score: 65%
- Dataset: 10,000 synthetic T2DM patient profiles

Model Design
------------

- Multi-task XGBoost models  
- Class-balanced training  
- 22 engineered features (clinical, demographic, behavioural)  
- SHAP explainability for feature insights  

Project Structure
-----------------

```

clinical-trial-prediction/
src/
data_generator.py
model_trainer.py
inference.py
demo/
app.py
requirements.txt

```

Usage
-----

Install dependencies:

```

pip install -r requirements.txt

```

Generate data:

```

cd src
python data_generator.py

```

Train models:

```

python model_trainer.py

```

Run inference:

```

python inference.py

```

Launch demo:

```

cd ../demo
python app.py

```

License
-------

MIT License.
```

