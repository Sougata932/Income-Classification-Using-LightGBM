# Income Classification Using LightGBM

## Problem Statement
This is a supervised binary classification project that predicts whether an individual's annual income exceeds $50,000, using demographic, educational and employment data from the U.S. Census Bureau Adult database.

| Class | Meaning | Records |
|---|---|---|
| 0 | Income of $50,000 or less | 24,720 |
| 1 | Income above $50,000 | 7,841 |

## Dataset
The file `data.csv` contains 32,561 records, 13 input features and the target column `Income`.

## Tools Used
Python, NumPy, pandas, Matplotlib, Seaborn, SciPy, scikit-learn, LightGBM and SHAP.

## Methodology
1. **Libraries and data:** Imported the required libraries and inspected the dataset.
2. **Missing values:** Replaced missing entries in Workclass, Occupation and Country with the category "Unknown".
3. **Exploratory analysis:** Plotted histograms for numerical features and bar charts for categorical features.
4. **Preprocessing:** Encoded the target as 0 and 1, split the data into 80% training and 20% testing, and applied one-hot encoding to categorical features.
5. **Base model:** Trained a LightGBM classifier with default parameters.
6. **Randomized Search:** Tested 20 parameter combinations with 5-fold cross-validation.
7. **Grid Search:** Tested 324 parameter combinations with 5-fold cross-validation.

## Additional Work Beyond the Basic Structure
- **Stratified splitting:** Preserved the class proportions in the training and test sets.
- **Leakage prevention:** Fitted the encoder on the training data only.
- **Rare category grouping:** Combined categories below 3% frequency to reduce sparse features.
- **Cross-validation of the base model:** Provided a reliable baseline for comparison.
- **Confusion matrix and ROC AUC:** Evaluated the model beyond accuracy.
- **Feature importance:** Showed which features LightGBM used most often for splitting.
- **SHAP analysis:** Explained how features influence overall and individual predictions.

## Results
| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC | CV ROC AUC |
|---|---|---|---|---|---|---|
| Base | 87.5% | 0.78 | 0.67 | 0.72 | 0.930 | 0.926 |
| Randomized Search | 87.7% | 0.79 | 0.67 | 0.72 | 0.931 | 0.926 |
| Grid Search | 87.6% | 0.79 | 0.66 | 0.72 | 0.931 | 0.927 |

Precision, recall and F1 score refer to the class earning above $50,000. ROC AUC is calculated from predicted probabilities on the test set.

## Key Findings
- All three models perform almost identically, so tuning gave very little improvement over the default model.
- According to SHAP values for the Randomized Search model, the most influential features are being married with a civilian spouse, age, capital gain, years of education and weekly working hours.
- The model identifies lower-income individuals much better than higher-income individuals.

## How to Run
1. Install the libraries: `pip install numpy pandas lightgbm scikit-learn matplotlib seaborn scipy shap notebook`
2. Place `data.csv` and `income_classification_lightgbm.ipynb` in the same folder.
3. Open the notebook and run all cells. Grid Search takes several minutes.

## Limitations
- The `subsample` parameter has no effect unless `subsample_freq` is also set.
- Feature importance counts splits, so continuous features such as `fnlwgt` can rank highly without having a large effect on predictions.
- The classes are imbalanced, and the decision threshold has not been tuned.
