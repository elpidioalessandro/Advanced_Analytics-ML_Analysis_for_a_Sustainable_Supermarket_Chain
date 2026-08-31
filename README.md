# Advanced Analytics - ML Analysis for a Sustainable Supermarket Chain
Final project for the Advanced Analytics course at start2impact University. It simulates a data analysis engagement for a supermarket chain, tackling three distinct machine learning problems on real datasets, with a strong focus on methodological correctness and honest interpretation of results.

The project was reviewed by a Senior Big Data Engineer and refined through multiple feedback cycles, integrating more advanced techniques at each iteration.
 
## The common thread
 
One principle runs through all three blocks: **a more complex model is not a better model.** Its effectiveness depends on the presence of signal in the data and on a sufficient amount of observations — not on the sophistication of the algorithm. This emerges concretely, with numbers, in each of the three analyses.
 
 
## The three problems
 
### 1. Regression — predicting profitability
Predicting customer `Rating` from sales data.
- Exploratory analysis (descriptive statistics, skewness, correlation matrix, bivariate analysis)
- One-hot encoding via `ColumnTransformer` with `OneHotEncoder`, fitted on the training set only to prevent **data leakage**
- Linear vs Polynomial Regression comparison

**Result:** `Rating` has near-zero correlation with the available features. The models fail not because of an implementation error, but because there is no signal in the data — the polynomial model, being more complex, performs slightly worse due to overfitting.
 
### 2. Classification — apple quality
Classifying quality (good/bad) from physical characteristics.
- Dataset cleaning (removal of a spurious row, type conversion)
- Logistic Regression vs Decision Tree
- Feature importance and business interpretation
- Unsupervised clustering (K-Means) with systematic choice of *k* (elbow method, silhouette score), visualization via **PCA**, and comparison with **DBSCAN** (including parameter tuning)

**Result:** the Decision Tree (81% accuracy) outperforms Logistic Regression (75%) by modeling non-linear relationships. Unsupervised clustering separates the classes only at ~58%, highlighting the value of labels. Silhouette, PCA, and DBSCAN all converge: the apples do not form well-separated natural clusters.
 
### 3. Time series — revenue evolution
Analyzing the evolution of `gross income` over time.
- Series reconstruction and aggregation, time conversion
- Linear Regression vs XGBoost

**Result:** both models fail — linear regression due to rigidity, XGBoost due to overfitting from data scarcity (~89 days, a single feature). This confirms that a model's power requires adequate data to be expressed.

 
## Tech stack
 
Python · pandas · NumPy · scikit-learn · SciPy · XGBoost · matplotlib · seaborn · Google Colab
 
## Structure
 
- `ElpidioAlessandroMoretti_AdvancedAnalytics.ipynb` — full notebook with code, outputs, and interpretive commentary
- `data/` — datasets used (`supermarket_sales.csv`, `apple_quality.csv`)
## How to read it
 
The notebook is meant to be read top to bottom: each section alternates commented code with text cells explaining the *why* behind the choices, not just the *how*.
 
> **Note:** code comments and markdown explanations in the notebook are written in Italian. The code, outputs, and this README are self-explanatory for non-Italian readers.
 
## Datasets

The two datasets (`supermarket_sales.csv`, `apple_quality.csv`) were provided as part of the start2impact Advanced Analytics course and are included in the `data/` folder for reproducibility. They are used here for educational purposes only; all rights remain with their original authors.
