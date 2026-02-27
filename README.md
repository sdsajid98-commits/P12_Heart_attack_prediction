# Heart Attack Prediction Using Machine Learning

This project predicts the likelihood of a heart attack in patients using clinical and demographic data. It uses various machine learning models and identifies the most effective one for accurate predictions.

---

## Problem Definition

Predict the chance of a heart attack based on given patient data, including vital signs, lab results, and demographic information.

---

## Dataset

- Source: Medicaldataset.csv
- Size: 1,319 rows × 9 columns
- Features:
  - Age, Gender, Heart rate
  - Systolic blood pressure, Diastolic blood pressure
  - Blood sugar, CK-MB, Troponin
- Target: Result (0 = negative, 1 = positive)

---

## Libraries Used

- Data Analysis: pandas, numpy
- Visualization: matplotlib, seaborn
- Model Selection & Preprocessing: scikit-learn (train_test_split, GridSearchCV, cross_val_score)
- Models: Logistic Regression, k-NN, SVM, Decision Tree, Random Forest, Gradient Boosting, AdaBoost, Naive Bayes, Neural Networks, LDA, QDA
- Metrics: accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
- Other: pickle (for saving model)

---

## Workflow

1. Data Exploration
   - Check data types, missing values, and distributions.
   - Visualize feature distributions and correlations.
   - Examine relationships between features and target using boxplots and heatmaps.

2. Data Preprocessing
   - Convert target column Result to numeric (0 = negative, 1 = positive).
   - Split dataset into features (X) and target (y).
   - Train-test split (70% training, 30% testing).

3. Modeling
   - Evaluate multiple classification models:
     - Logistic Regression, k-NN, SVM, Decision Tree, Random Forest, Gradient Boosting (GBM), AdaBoost, Naive Bayes variants, Neural Networks, LDA, QDA.
   - Identify the best model based on Accuracy and F1 Score.
   - Gradient Boosting Machine (GBM) performed best.

4. Hyperparameter Tuning
   - Performed GridSearchCV on GBM with parameters: n_estimators, learning_rate, max_depth, min_samples_split.
   - Selected optimal parameters for best performance.

5. Model Evaluation
   - Test set metrics:
     - Accuracy: 98.74%
     - Precision: 98.75%
     - Recall: 98.74%
     - F1-Score: 98.74%
   - Confusion matrix and classification report visualizations.
   - Cross-validation for multiple metrics (accuracy, precision, recall, F1-weighted).

6. Saving the Model
   - Exported trained GBM model using pickle (gbm_model.pkl) for deployment or future use.

---

## Visualizations

- Feature Normalization Check: images/check the normalization of data.png
- Feature vs Target Comparisons: images/effect of each feature on the target.png
- Correlation Heatmap: images/corr heatmap.png
- Best Model Metrics: images/best model.png
- Confusion Matrix: images/confusion matrix.png
- Classification Report: images/Classification Report.png
- Cross-Validation Metrics: images/Cross-Validation Scores for Different Metrics.png

---

## How to Run

1. Install required packages:
   pip install numpy pandas matplotlib seaborn scikit-learn

2. Place Medicaldataset.csv in the project folder.

3. Run the workflow script:
   python heart_attack_prediction.py

4. The script will:
   - Load and preprocess the data
   - Train multiple ML models
   - Evaluate and visualize results
   - Save the best-performing model (gbm_model.pkl)

---

## Notes

- This is a strong portfolio project showcasing:
  - End-to-end ML workflow
  - Feature analysis and visualization
  - Model comparison, hyperparameter tuning, and evaluation
- High predictive performance (98%+ accuracy) makes it impressive for healthcare ML applications.
- All visualizations are saved for documentation and portfolio display.
