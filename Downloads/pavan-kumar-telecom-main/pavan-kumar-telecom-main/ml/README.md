# Telecom Fraud & SIM-Abuse Detection — Machine Learning Pipeline

This repository contains the machine learning subsystem for the Telecom Fraud Detection platform.

## Architecture

```
ml/
├── generate_dataset.py       # Configurable synthetic Call Detail Record (CDR) dataset generator
├── models/
│   ├── random_forest.py      # Random Forest classifier with balanced class weighting
│   ├── xgboost_model.py      # XGBoost gradient boosted trees classifier
│   ├── isolation_forest.py   # Unsupervised Isolation Forest for zero-day anomaly detection
│   ├── train.py              # Orchestrator to train, evaluate, and save models
│   └── evaluate.py           # Precision, Recall, F1, ROC-AUC, and Confusion Matrix
└── README.md
```

## Features Analyzed
- `calls_per_day`: Outgoing call volume
- `sms_per_day`: SMS dispatch rate (identifies SMS spam / SIM boxes)
- `avg_call_duration`: Average duration in seconds
- `data_usage_gb`: Daily data transfer volume
- `unique_contacts`: Destination entropy / diversity
- `recharge_count`: Payment and recharge frequency
- `night_activity`: Off-peak hours activity ratio
- `location_changes`: Cell tower mobility frequency

## Hybrid Detection Strategy
1. **Supervised Classification**: Random Forest and XGBoost trained with SMOTE class imbalance compensation to detect known fraud signatures.
2. **Unsupervised Anomaly Detection**: Isolation Forest identifies behavioral outliers without relying on historical fraud labels.
3. **Composite Scoring**: Outputs are combined into a standardized 0–100 risk score.
