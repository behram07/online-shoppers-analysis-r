# Online Shoppers Analysis

Exploratory analysis, purchase prediction and model explanation on the UCI **Online Shoppers Purchasing Intention** dataset, written in R. University project for *Visual Data Analysis & Data Mining* at Hochschule Kaiserslautern (WS 2026/27).

**Goal:** predict whether a website session ends in a purchase (`Revenue`), and understand which factors drive that prediction.

**Live reports (no installation, no GitHub account needed): https://behram07.github.io/online-shoppers-analysis-r/**

**Data source:** [UCI Machine Learning Repository – Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) (DOI: [10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q))

The analysis is split into three R Markdown notebooks. Each one is available as a rendered report, and the source code is in this repository:

| Notebook | What it covers | Rendered |
|---|---|---|
| `online_shoppers_eda.Rmd` | Data cleaning, distributions, correlations, hypothesis tests, stratified analysis | [View](https://behram07.github.io/online-shoppers-analysis-r/online_shoppers_eda.nb.html) |
| `prediction_shoppers.Rmd` | Four classifiers, cross-validation, cutoff selection, bootstrap of regression coefficients | [View](https://behram07.github.io/online-shoppers-analysis-r/prediction_shoppers.nb.html) |
| `feature_selection_und_xai.Rmd` | Feature selection (filter, RFE, forward selection) and explainable AI (permutation importance, PDP/ICE, SHAP) | [View](https://behram07.github.io/online-shoppers-analysis-r/feature_selection_und_xai.nb.html) |

## Dataset

[Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) (UCI Machine Learning Repository, CC BY 4.0): 12,330 sessions with 17 features, one session per user over one year. 125 duplicate rows were removed, which leaves 12,205 sessions. Only about 16% of the sessions end in a purchase, so the classes are strongly imbalanced.

Source: Sakar, C. O., Polat, S. O., Katircioglu, M. & Kastro, Y. (2019). *Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks.* Neural Computing and Applications. Dataset: UCI Machine Learning Repository, [https://doi.org/10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q).

## Approach and results

**1. Exploratory analysis**
- Most behavior variables are right-skewed with many zeros (for example `PageValues` is 0 in about 78% of sessions).
- `PageValues` shows the strongest link to purchases: sessions with `PageValues = 0` end in a purchase only about 4% of the time.
- Hypothesis tests (t-test with Wilcoxon, Fisher, chi-squared) and a stratified analysis. New visitors buy more often than returning visitors in almost every month, while the weekend effect partly reverses by visitor type (partial Simpson's paradox).

**2. Prediction**
- Logistic regression, decision tree (CART), kNN and Random Forest, trained with 5-fold cross-validation on an 80/20 stratified split, optimized for AUC.
- Random Forest performed best with a test AUC of about 0.93, ahead of logistic regression (about 0.89), decision tree (about 0.86) and kNN (about 0.81). Cross-validation and test AUC agree closely, so there is no sign of overfitting.
- Accuracy is misleading here: always predicting "no purchase" already reaches about 84%. The default cutoff of 0.5 finds only about 55% of buyers with the Random Forest. A cutoff of about 0.17, chosen on cross-validated predictions rather than on the test set, raises sensitivity to about 88% at a specificity of about 84%.
- Bootstrap (B = 200) of standardized logistic regression coefficients to check how stable each effect is.

**3. Feature selection and explainability**
- Three selection approaches on 53 dummy-encoded features: Random Forest importance (filter), recursive feature elimination, and greedy forward selection with logistic regression.
- A Random Forest with 10 selected features reaches about the same test AUC as one with all 53 features.
- Explanations with permutation feature importance, partial dependence and ICE plots, and SHAP values (`kernelshap`, `shapviz`), including local explanations of correctly and wrongly classified sessions.
- Main findings: `PageValues` dominates the model, November has a clearly higher purchase probability, and low exit rates only help in sessions that visited valuable pages (an interaction visible in ICE curves and the 2D PDP).

## Limitations

- `PageValues` is derived from pages visited before a completed transaction, so it partly depends on the target itself (possible **data leakage**). A model meant to predict early in a session would likely perform worse. The wrongly classified sessions in the SHAP analysis show that the model relies heavily on this one feature.
- January and April are missing, and February and June contain very few sessions. Some categories (for example single browser or traffic type codes) have too few purchases for reliable estimates.
- All results describe associations, not causes.

## Run it yourself

Requirements: R and RStudio. The dataset is included in the `data/` folder (the notebooks read it from there). Install the packages:

```r
install.packages(c(
  "readr", "dplyr", "tidyr", "tibble", "forcats", "ggplot2", "ggcorrplot", "RColorBrewer",
  "caret", "ranger", "randomForest", "rpart", "rpart.plot", "e1071", "kernlab", "pROC",
  "doParallel", "iml", "kernelshap", "shapviz", "gridExtra"
))
```

Run the notebooks in the order `online_shoppers_eda` → `prediction_shoppers` → `feature_selection_und_xai`. Knitting the feature selection notebook takes several minutes (the SHAP computation alone about 5 minutes).

## Tools

R, tidyverse, ggplot2, caret, ranger, pROC, iml, kernelshap, shapviz

## Author

Behram Erol
