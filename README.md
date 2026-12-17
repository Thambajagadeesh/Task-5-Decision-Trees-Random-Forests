# Task 5: Decision Trees and Random Forests

## Project Overview

This project demonstrates the implementation and evaluation of Decision Tree and Random Forest classifiers using a heart disease dataset. The primary objective is to understand tree-based machine learning algorithms, analyze overfitting, optimize model complexity, and evaluate classification performance.

## Internship Details

- Organization: Elevate Labs
- Domain: Artificial Intelligence and Machine Learning
- Task: Decision Trees and Random Forests
- Author: Thamba Jagadeesh

## Objectives

- Train and visualize a Decision Tree classifier.
- Analyze overfitting and optimize tree depth.
- Train a Random Forest classifier.
- Compare classification model performance.
- Analyze and visualize feature importance.
- Evaluate model consistency using cross-validation.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Graphviz
- Visual Studio Code
- Git and GitHub

## Dataset

The project uses the Heart Disease dataset (`heart.csv`).

- Original records: 1,025
- Records after duplicate removal: 302
- Input features: 13
- Target variable: target
- Classification type: Binary classification

## Project Workflow

1. Dataset loading and exploration
2. Data cleaning and preprocessing
3. Feature and target separation
4. Training and testing data splitting
5. Decision Tree classification
6. Decision Tree visualization
7. Overfitting analysis
8. Tree depth optimization
9. Random Forest classification
10. Model performance comparison
11. Feature importance analysis
12. Cross-validation

## Model Evaluation

Three models are evaluated:

- Decision Tree Classifier
- Optimized Decision Tree Classifier
- Random Forest Classifier

The evaluation metrics include accuracy, precision, recall, F1-score, ROC-AUC, confusion matrices, and cross-validation accuracy.

Tree depth is optimized using five-fold stratified cross-validation on the training dataset. Nested cross-validation is used to evaluate the optimized Decision Tree procedure.

## Repository Structure

```text
Task-5-Decision-Trees-Random-Forests/
├── dataset/
│   └── heart.csv
├── results/
│   ├── overfitting_analysis.csv
│   ├── tree_depth_optimization.csv
│   ├── model_comparison.csv
│   ├── feature_importance.csv
│   └── cross_validation_results.csv
├── visualizations/
├── decision_tree_random_forest.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Execution

Clone the repository:

```bash
git clone https://github.com/Thambajagadeesh/Task-5-Decision-Trees-Random-Forests.git
cd Task-5-Decision-Trees-Random-Forests
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Install the Graphviz system application and ensure its executable is available in the system PATH.

Run the project:

```bash
python decision_tree_random_forest.py
```

## Results

Model evaluation results are available in the `results` directory. Decision Tree diagrams, confusion matrices, feature importance charts, and performance comparison graphs are available in the `visualizations` directory.

## Conclusion

This project demonstrates the practical application of tree-based classification algorithms, model optimization, ensemble learning, and cross-validation. It provides an understanding of the relationship between model complexity, overfitting, and generalization performance.

This project is intended for educational purposes and is not a clinical diagnostic system.

## Author

**Thamba Jagadeesh**

AI & ML Intern | Elevate Labs

GitHub: https://github.com/Thambajagadeesh