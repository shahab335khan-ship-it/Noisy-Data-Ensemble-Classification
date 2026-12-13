# Multi-Model Ensemble for Noisy Data Classification

**Student:** Shahab Ahmed Khan · **Roll No:** 24F-AI-139
**University:** Dawood University of Engineering and Technology (DUET), Karachi
**Course:** Machine Learning Practical (AI-3202) · **Assignment:** Complex Computing Problem (CLO 2, GA-5)

A complete machine-learning pipeline on the noisy Titanic survival data: preprocessing, three supervised models, ensemble learning
(Bagging and Boosting), overfitting control, and a controlled label-noise experiment.

## What is done

| Step | Implementation |
|---|---|
| Data preprocessing | median imputation (Age), most-frequent imputation (Embarked), IQR clipping + log of Fare, standardisation, one-hot encoding, mutual-information feature selection, removal of ID-like columns, Title / FamilySize / HasCabin features |
| Base models | Decision Tree, Gaussian Naive Bayes, SVM (RBF), compared with stratified 5-fold cross-validation |
| Ensembles | Bagging (full-depth and pruned trees), AdaBoost |
| Overfitting | train-vs-validation curves; pruning (`max_depth`, `ccp_alpha`) and SVM regularisation (`C`) |
| Noise experiment | 5-30% of training labels flipped; accuracy on a clean test set |
| Performance analysis | accuracy, precision, recall, F1, confusion matrices |

All preprocessing lives inside scikit-learn pipelines, so every cross-validation fold learns its own imputation values, scaling and
feature selection (no data leakage). Seeds are fixed; running the notebook twice gives identical numbers.

## Results (held-out test set, 179 passengers)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Decision Tree (unpruned) | 0.765 | 0.701 | 0.681 | 0.691 |
| Naive Bayes | 0.743 | 0.639 | 0.768 | 0.697 |
| SVM (RBF) | 0.832 | 0.820 | 0.725 | 0.769 |
| Pruned Tree (depth 3) | 0.816 | 0.773 | 0.739 | 0.756 |
| Bagging (100 trees) | 0.821 | 0.785 | 0.739 | 0.761 |
| Bagging (pruned, depth 4) | 0.816 | 0.800 | 0.696 | 0.744 |
| AdaBoost (100 trees) | 0.782 | 0.714 | 0.725 | 0.719 |

Cross-validated accuracy (training part): Decision Tree 0.789, Naive Bayes 0.798, SVM 0.822, Bagging 0.815, pruned Bagging 0.817, AdaBoost 0.815.
With 179 test passengers the standard error of an accuracy is about 3 points, so small differences are not significant.

## Key findings

- **Overfitting:** the unpruned tree scores 0.975 on training data but 0.789 in cross-validation; pruning closes the gap (depth 3: 0.829 vs 0.822).
- **Ensembles vs single models:** ensembles beat the unpruned tree by about 2.6 points and are more stable across folds, but only match the SVM and the pruned tree on this small, mostly clean dataset.
- **Noise:** ensembling alone is not robust. Bagging of full-depth trees falls from 0.821 to 0.635 at 30% flipped labels (single tree: 0.623) because every tree memorises the flipped points. Bagging of pruned trees keeps 0.771 and the SVM 0.784. Ensembles help on noisy data when the base learners are regularised.

![Robustness to label noise](docs/label_noise_robustness.png)

## Repository contents

```
Ensemble_Noisy_Classification.ipynb   notebook with the full pipeline code with short comments (executed, outputs and plots included)
data/titanic.csv                      public Titanic dataset (also downloaded automatically when online)
docs/Ensemble_Report.pdf|docx         2-page report: preprocessing decisions, model comparison, conclusion
docs/*.png                            figures used in the report
requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook Ensemble_Noisy_Classification.ipynb      # Run All
```

Or open the notebook in Google Colab and choose Runtime, then Run all (no extra setup; the data downloads automatically).

## Limitations

One small dataset, a single train/test split, and a single noise model (random label flips). Conclusions about ensembles should be
re-checked on a larger, naturally noisy dataset such as UCI Bank Marketing.

## License

MIT, see [LICENSE](LICENSE). The Titanic dataset is public.
