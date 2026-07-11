# Heart-Disease-Predictor
Machine Learning project that predicts the likelihood of heart disease using Multiple Logistic Regression. Includes data preprocessing, feature scaling, model training, and performance evaluation on the Cleveland Heart Disease dataset.

---

# Project Overview

Heart disease is one of the leading causes of death worldwide. Early prediction can assist healthcare professionals in making informed decisions and providing timely treatment.

In this project, I built a Multiple Logistic Regression model to classify whether a patient has heart disease based on several medical attributes such as age, cholesterol level, blood pressure, chest pain type, and other clinical measurements.

---

# Dataset

This project uses the Cleveland Heart Disease Dataset, which contains patient medical records with 13 input features and one target variable.

Features used in the model:

* age – Age of the patient
* sex – Gender
* cp – Chest pain type
* trestbps – Resting blood pressure
* chol – Serum cholesterol
* fbs – Fasting blood sugar
* restecg – Resting electrocardiographic results
* thalach – Maximum heart rate achieved
* exang – Exercise-induced angina
* oldpeak – ST depression induced by exercise
* slope – Slope of the peak exercise ST segment
* ca – Number of major vessels colored by fluoroscopy
* thal – Thalassemia test result
* target – Heart disease diagnosis

The original target values range from 0 to 4. For this project, they were converted into a binary classification problem:

* 0 → No Heart Disease
* 1 → Heart Disease (original values 1–4)

---

# Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Seaborn
* Scikit-learn

---

# Machine Learning Workflow

The project follows a standard machine learning pipeline:

* Imported the dataset
* Performed exploratory data analysis (EDA)
* Checked for missing values
* Replaced missing values using median imputation
* Converted the target variable into binary classes
* Split the data into training and testing sets
* Standardized the features using StandardScaler
* Trained a Multiple Logistic Regression model
* Evaluated the model using multiple classification metrics

---

# Evaluation Metrics

The model was evaluated using:

* Accuracy
* Precision
* Recall
* F1-Score
* Confusion Matrix
* ROC-AUC Score
* ROC Curve

---

# Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

---

# ROC Curve

![ROC Curve](roc_curve.png)

---

# Project Structure

```text
Heart-Disease-Predictor/
│
├── Heart_Health_Predictor.py
├── processed.cleveland.data
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── confusion_matrix.png
└── roc_curve.png
```

---

# Installation

Clone the repository:

```bash
git clone <repository-url>
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python Heart_Health_Predictor.py
```

---

# Learning Outcomes

Through this project, I gained practical experience in:

* Data preprocessing
* Handling missing values
* Feature scaling using StandardScaler
* Binary classification using Logistic Regression
* Evaluating classification models
* Building an end-to-end machine learning pipeline using Scikit-learn

---

# Future Improvements

Possible improvements include:

* Hyperparameter tuning
* Cross-validation
* Feature engineering
* Comparing performance with Decision Trees, Random Forests, and Support Vector Machines
* Deploying the model as a web application using Flask or Streamlit

---

# License

This project is licensed under the MIT License.

---

# Author

Annchit Pathak

Automation & Robotics Engineering student with a strong interest in Machine Learning, Artificial Intelligence, Robotics, and Computer Vision.
