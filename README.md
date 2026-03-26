# Deep Neural Networks — Assignment

**Project:** Comparing Linear Models and Multi-Layer Perceptrons

**Student:** ADITHYA P L V S
**Student ID:** 2025AB05088

---

## Overview

This repository contains a Jupyter Notebook (`2025AB05088_assignment.ipynb`) implementing and comparing two models built from scratch on the Telco Customer Churn dataset:

- A baseline logistic regression (implemented from first principles using gradient descent).
- A Multi-Layer Perceptron (MLP) implemented with at least one hidden layer, ReLU activations, sigmoid output, and backpropagation.

The goal is to predict customer churn (binary classification) and evaluate models primarily by F1-score (chosen because the dataset is moderately imbalanced).

---

## Dataset

- Name: Telco Customer Churn
- Source: Kaggle
- Samples: 7,043 rows
- Features (approx): 19 (excluding the target `Churn`)
- Problem type: Binary classification

Problem statement (short): Predict whether a customer will churn using contract type, service usage, demographic and billing features. This helps telecom companies proactively identify customers at risk of leaving.

Primary evaluation metric: F1-Score — chosen to balance precision and recall on an imbalanced dataset.

---

## Notebook contents

The notebook `2025AB05088_assignment.ipynb` includes the following sections:

1. Dataset selection and loading
2. Data preprocessing (cleaning, encoding, scaling, train/test split)
3. Baseline model (Logistic Regression) implemented from scratch
4. MLP implemented from scratch (forward/backward passes, training loop)
5. Evaluation and metric computation
6. Visualizations (training loss, performance comparison)
7. Analysis and discussion

---

## Preprocessing steps (high level)

- Cleaned `Churn` target and removed invalid rows
- Converted `TotalCharges` to numeric and imputed missing values with median
- Dropped `customerID` and duplicates
- Encoded binary categorical columns (e.g., `Partner`, `Dependents`) as 0/1
- One-hot encoded remaining categorical features (using scikit-learn's OneHotEncoder)
- Scaled numeric features using MinMaxScaler (configurable to StandardScaler)
- Stratified train/test split (80/20)
- Optional oversampling function provided (disabled by default)

---

## Models implemented (from scratch)

- Baseline: Logistic Regression
  - Sigmoid activation, binary cross-entropy loss
  - L2 regularization option
  - Manual gradient computation and gradient descent updates

- MLP: Multi-Layer Perceptron
  - Architecture configurable (example used: `[n_features, 16, 8, 1]`)
  - ReLU activation for hidden layers
  - Sigmoid activation for output
  - Forward and backward propagation implemented manually
  - L2 regularization supported
  - Hyperparameter search over learning rates and L2 strengths
  - Threshold search on validation set to optimize F1

All implementations avoid using sklearn models for the learners (sklearn used only for preprocessing and metrics).

---

## Results (as recorded in the notebook)

> NOTE: These numbers are pulled from the notebook's final results. Run the notebook to reproduce exact numbers on your environment.

- Baseline (Logistic Regression)
  - Test accuracy: ~0.8036
  - Precision: ~0.6622
  - Recall: ~0.5269
  - F1-score: ~0.5868
  - Loss decreased during training (demonstrated in notebook)

- MLP (best configuration found via validation)
  - Architecture: [n_features, 16, 8, 1]
  - Test accuracy: ~0.7858
  - Precision: ~0.5983
  - Recall: ~0.5806
  - F1-score: ~0.5894
  - Loss decreased during training (demonstrated in notebook)

- Improvement (MLP F1 - Baseline F1): ~0.00253 (≈0.43% relative)

---

## How to run

1. Install dependencies (recommended inside a virtual environment):

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

If you don't have a `requirements.txt`, here are the main dependencies used:

```powershell
pip install numpy pandas matplotlib scikit-learn jupyter
```

2. Open the notebook in Jupyter:

```powershell
jupyter notebook "2025AB05088_assignment.ipynb"
```

3. In Jupyter: Kernel → Restart & Run All (this ensures all cells run top-to-bottom).

4. Inspect outputs, figures, and the `get_assignment_results()` function which returns a structured dictionary with final numbers.

---

## Files in this repository

- `2025AB05088_assignment.ipynb` — main notebook (contains code, models, results, visualizations, and analysis).
- `telco_customer_churn.csv` — dataset used (Kaggle copy).
- `README.md` — this file.

---

## Notes & recommendations for GitHub / LinkedIn showcase

- Add a short pinned description on your GitHub repo highlighting the F1-score improvement and that both models were implemented from scratch.
- In a LinkedIn post, include a brief summary and a screenshot of the loss curves + a link to the notebook on GitHub or NBViewer. Mention the skill highlights: manual backpropagation, handling imbalanced data, and hyperparameter search.
- If sharing publicly, ensure you do not publish any private credentials. The dataset used is publicly available on Kaggle.

---

## License

This project is released under the MIT License. Feel free to reuse and adapt the code for learning and portfolio purposes.

---

## Contact

- Student: ADITHYA P L V S
- Student ID: 2025AB05088