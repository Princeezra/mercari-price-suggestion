# Mercari Price Suggestion Challenge: Automated Pricing System

## Project Overview 🎯

This project implements an automated price recommendation system using a large, real-world dataset from Mercari, a community-driven e-commerce platform. The primary goal is to **predict the optimal listing price** for products based on unstructured text (name and description), brand information, and item condition.

This exercise is crucial for understanding how to build a robust machine learning pipeline for **high-dimensional data** (a mix of sparse text, categorical, and numerical features).

## Data & Goal

| Feature | Detail |
| :--- | :--- |
| **Dataset** | Mercari Price Suggestion Challenge (1.4 million items) |
| **Task** | Regression (Predicting `price`) |
| **Evaluation Metric** | **RMSLE** (Root Mean Squared Logarithmic Error), chosen for its ability to measure percentage error, which is critical for price modeling. |

## Methodology Highlights 🛠️

The primary technical challenge was converting unstructured text into numerical features for the models.

1.  **Data Preprocessing:** Handled missing values (e.g., filling missing brands with "Unknown") and applied **Log Transformation** to the skewed target variable (`price`).
2.  **Feature Engineering:**
    * **Text Vectorization:** Used **TF-IDF (Term Frequency-Inverse Document Frequency)** on the `name` and `item_description` fields to create over **11,000 features**.
    * **Feature Combination:** Used `scipy.sparse.hstack` to efficiently combine the sparse TF-IDF features with one-hot encoded and binarized categorical features (`brand_name`, `shipping`, `item_condition_id`).
3.  **Modeling:** Tested three different regression algorithms:
    * **Ridge Regression (Linear Model)**
    * **Support Vector Machine (SVR) Approximation**
    * **Multi-Layer Perceptron (Neural Network)**

## Results & Interpretation 📈

| Model | RMSLE (on 20k Sample) | Conclusion |
| :--- | :--- | :--- |
| **Ridge Regression** | **0.5840** | **Best Performer:** Highly effective for sparse, high-dimensional text data. |
| **Neural Network** | 0.6198 | Competitive, but slightly less robust than the penalized linear model. |
| **Random Forest** | 0.6781 | **Weakest Performer:** Tree-based models struggled with the sparse, wide feature space. |

### Key Findings:

The strongest predictor of price in this domain is a **linear combination** of the features derived from the **text description and brand name**. The winning model was the fast and simple **Ridge Regression**, demonstrating that model selection is dependent on the data's inherent structure.

## Dependencies & Setup

To run this project, ensure you have the following Python libraries installed:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
