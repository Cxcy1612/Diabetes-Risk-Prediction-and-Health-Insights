

***

## Project Overview

This project develops data-driven solutions for diabetes risk prediction and population health segmentation using the CDC Diabetes Health Indicators dataset. Following the CRISP-DM framework, the study integrates supervised and unsupervised learning techniques to support early detection and data-informed healthcare decision-making.

The dataset contains 253,680 survey responses describing demographic, behavioral, and clinical health indicators.

***

## Objectives

The project aims to:

* Predict diabetes risk using machine learning models

* Identify key drivers of disease risk

* Segment the population into clinically meaningful groups

* Evaluate cost-sensitive decision thresholds for medical screening

* Provide interpretable insights using SHAP

***

## Dataset

Source: U.S. Centers for Disease Control and Prevention (CDC)

Target Variable:

* Diabetes_binary — indicates whether an individual has diabetes.

Key Feature Categories:

* Demographics (Age, Sex, Income, Education)

* Lifestyle (Smoking, Physical Activity, Alcohol Consumption)

* Clinical Indicators (BMI, Blood Pressure, Cholesterol)

* Self-reported Health Status

***

## Project Structure

```
├── data/
│   ├── raw/
│   └── processed/
├── dataprocess/
│   ├── build_feature.py
│   ├── preprocess.py
│   └── config.py
├── classification/
│   ├── pipeline.py
│   ├── model_eval.py
│   └── models/
├── clustering/
│   └── experiments/
├── results/
│   ├── plots/
│   └── tables/
└── notebooks/

```

***

## Data Processing

Preprocessing steps included:

* Duplicate removal

* Outlier filtering (BMI < 10 or > 80)

* Value clipping for health indicators

* Feature standardization

* Feature engineering

### Engineered Features

* BMI_Risk — categorical BMI thresholds

* HealthBurden — combined physical and mental health days

* LifestyleRisk — aggregated behavioral risk factors

* Risk Score — composite metabolic indicator

Two datasets were constructed:

* Supervised dataset for classification

* Unsupervised dataset for clustering

To prevent leakage, all target-related signals were removed from the clustering data.

***

## Classification

Class imbalance was addressed using SMOTE, improving minority-class representation.

### Models Evaluated

* Logistic Regression

* Support Vector Machine

* Random Forest

* LightGBM

* XGBoost

### Best Model: XGBoost

| Metric  | Score  |
| :------ | :----- |
| ROC-AUC | 0.8285 |
| PR-AUC  | 0.698  |
| F1      | 0.567  |

Five-fold cross-validation confirmed stable performance:

* OOF ROC-AUC: 0.8277

* OOF PR-AUC: 0.6993

***

## Top-K Risk Screening

Ranking individuals by predicted probability significantly improved screening efficiency:

| Top Population | Capture Rate | Lift  |
| :------------- | :----------- | :---- |
| Top 5%         | 14.1%        | 2.81× |
| Top 10%        | 26.3%        | 2.63× |
| Top 20%        | 46.1%        | 2.30× |

This demonstrates the model’s practical value for targeted intervention strategies.

***

## Cost-Sensitive Threshold Optimization

Because missing high-risk patients is more critical than issuing false alarms, a cost-sensitive framework was applied:

```
Cost = 15 × FN + 3 × FP

```

Optimal threshold: 0.217

Results:

* Recall: 0.926

* Precision: 0.452

This trade-off is appropriate for healthcare scenarios prioritizing early detection.

***

## Model Interpretability

SHAP analysis identified the strongest predictors:

* High blood pressure

* General health status

* Age

* Cholesterol

* BMI

Socioeconomic variables also contributed, highlighting potential health disparities.

Additional explainability analyses are available in the project notebooks.

***

## Clustering Analysis

Two approaches were evaluated:

* PCA + K-Means

* PCA + HDBSCAN

### Final Choice: K-Means

K-Means produced more interpretable population segments.

### Identified Groups

* Low-risk healthy population

* Behavioral risk group

* High-risk medically burdened group

These segments can support resource prioritization and preventive strategies.

HDBSCAN generated fragmented clusters with substantial noise, suggesting weaker density structure in the data.

***

## Limitations

Key limitations include:

* Cross-sectional survey data

* Potential feature constraints

* Moderate cluster separation

* External validity considerations

***

## Deployment Considerations

The model is designed as a clinical decision-support tool, not a replacement for medical judgment.

Potential NHS integration could enable automated risk scoring during routine health checks, supporting earlier intervention.

Ethical risks — including bias, misclassification, and data privacy — must be carefully managed before real-world deployment.

***

## Conclusion

This project demonstrates that machine learning can effectively support early diabetes detection and population-level health management.

Future work may explore:

* Longitudinal modeling

* Survival analysis

* Deep learning approaches

* Fairness-aware algorithms

***

