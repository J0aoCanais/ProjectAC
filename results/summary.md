# Summary of the results

Values on the test set (3000 patients), as mean ± standard deviation over 10 training/validation/test splits (60/20/20). The hyperparameters and features of each model were chosen on the validation set.

## Best models

| Metric | Best model | Value |
|---|---|---|
| Accuracy | SVM RBF | 0.793 ± 0.005 |
| Macro F1 | Stacking | 0.746 ± 0.005 |
| BACC (macro sensitivity) | Fisher LDA and Mahalanobis | 0.741 ± 0.006 |
| ROC-AUC | Random Forest | 0.913 ± 0.003 |

Always predicting "Low" already gives 0.60 accuracy, so macro F1 and BACC are more reliable.

## All classifiers

| Classifier | Features | Accuracy | Macro F1 | BACC | ROC-AUC |
|---|---|---|---|---|---|
| Stacking | extra (min-max) | 0.788 | **0.746** | 0.739 | 0.908 |
| AdaBoost | LDA | 0.787 | 0.744 | 0.733 | 0.883 |
| SVM RBF | original | **0.793** | 0.744 | 0.728 | 0.893 |
| SVM linear | original | 0.792 | 0.742 | 0.728 | 0.885 |
| Decision Tree | LDA | 0.787 | 0.742 | 0.731 | 0.907 |
| kNN | LDA | 0.788 | 0.740 | 0.726 | 0.912 |
| Random Forest | extra | 0.789 | 0.739 | 0.725 | **0.913** |
| Bayes (QDA) | PCA | 0.783 | 0.734 | 0.716 | 0.911 |
| Fisher LDA | selection | 0.757 | 0.733 | **0.741** | 0.907 |
| Min. distance (Mahalanobis) | selection | 0.757 | 0.733 | **0.741** | 0.907 |
| Min. distance (Euclidean) | LDA | 0.746 | 0.726 | 0.735 | 0.911 |

The first seven have very close F1 (0.739 to 0.746), so none is clearly better. The linear SVM is a good choice because it is simpler.

## Features

- The most important are fasting blood sugar and HbA1c (and their product).
- With only 3 selected features (fasting blood sugar × HbA1c, age × BMI and age) the F1 is already close to the best.
- Reducing the features helps mainly kNN (F1 from 0.670 with the original features to 0.740 with LDA) and Bayes (from 0.664 to 0.734 with PCA).
- Min-max scaling makes kNN (0.484 vs 0.696 with z-score) and the Euclidean distance (0.542 vs 0.697) much worse.

## Errors

- Almost all errors are between neighbouring classes. With Stacking, only 1.4% of the High patients are classified as Low.
- Moderate is the hardest class (F1 of 0.60, against 0.88 for Low and 0.76 for High).
- The data are synthetic and contain random noise. An ideal classifier, which knows the risk formula but not the noise, reaches 0.795 accuracy and 0.746 F1. Our models are already at that limit.
- With minimum-risk Bayes (c = 1.5), the sensitivity for High rises from 0.63 to 0.67 and for Moderate from 0.62 to 0.70, but for Low it drops from 0.88 to 0.82.

## Clustering (extra)

The clusters do not match the risk classes. The best was hierarchical clustering with complete linkage (BACC of 0.49); always predicting "Low" gives 0.33.

## Conclusion

Risk can be predicted with about 79% accuracy, mainly from fasting blood sugar and HbA1c. What is left to gain is noise in the data, not a problem of the models.
