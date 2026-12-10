# Model card: churn prediction

## Summary

A logistic regression that gives each telecom customer a probability of leaving, and a rule that flags customers for a retention offer. It was built on a public customer churn dataset of 7,043 customers, of whom 26.5% churned.

On a test set of 1,409 customers it ranks churners well (ROC-AUC 0.846, 95% range 0.824 to 0.866) and its probabilities are close to honest (Brier score 0.136, against about 0.195 for a constant guess). At the chosen threshold of 0.198 it flags 681 customers and catches 321 of the 374 churners.

Under my assumed costs (an offer costs 1, a lost customer costs 5) the total cost is 946 (range 872 to 1,026). Flagging everyone would cost 1,409 and flagging nobody 1,870. The costs are assumptions, not measurements; see Limitations.

## Model served

The API (`src/app.py`) loads `src/churn_pipeline.pkl` and `src/threshold.json` once at startup. Both files are in the repository. They are the pipeline and threshold I evaluated here, so the model that is evaluated is the model that is served. An earlier XGBoost model was removed from the repository.

## Intended use

Ranking customers for a retention offer, so a team can decide whom to contact first. It is a portfolio project on a public dataset. It is not a production system and it has not been used on real customers.

## Data

The public Telco Customer Churn file (`WA_Fn-UseC_-Telco-Customer-Churn.csv`): 7,043 customers, 21 columns, 26.5% churned. Blank `TotalCharges` values were set to 0. I added three features: `tenure_group`, `charges_per_month` and `is_high_value` (monthly charges above 70). The customer ID was dropped. All other columns are inputs, including `gender`, `SeniorCitizen`, `Partner` and `Dependents`.

## How I built and evaluated it

- **Split.** 80% train (5,634 customers, 1,495 churners) and 20% test (1,409 customers, 374 churners), stratified, `random_state=42`. The file has no dates, so a split by time was not possible.
- **Cross-validation.** 5-fold, stratified. Resampling (SMOTE) ran inside each fold, on the training part only. In my first version it ran before the folds, which let information leak across them and gave a cross-validated ROC-AUC of 0.93 against 0.82 on held-out data.
- **Model choice.** Cross-validated ROC-AUC: logistic regression 0.848, XGBoost 0.823, random forest 0.819. Cross-validated PR-AUC: logistic regression 0.666, XGBoost 0.629, random forest 0.599. I kept logistic regression.
- **Resampling.** SMOTE, class weights and nothing gave PR-AUC within noise of each other (logistic regression 0.666, 0.668, 0.669). I use nothing.
- **Threshold.** Chosen on out-of-fold predictions from the training data, with a cost rule: an offer to any flagged customer costs 1, and a churner who is not flagged costs 5. That gave 0.198. The threshold that maximises F1 is 0.328, with a higher cost on the training data (3,914 against 3,722).
- **Calibration.** On out-of-fold predictions the Brier score is 0.1337 against 0.1949 for a constant guess, and the calibration curve follows the diagonal. Isotonic calibration did not help (0.1342), so I use the raw probabilities. A threshold of 0.198 is close to the 1/5 that the cost rule predicts for honest probabilities.
- **Test set.** Scored once in this pass, with the model and threshold above. Ranges are 95% bootstrap ranges from 1,000 resamples of the test customers (`scripts/churn_test_range.py`).

## Results on the test set

| Measure | Result | 95% range |
|---|---|---|
| ROC-AUC | 0.846 | 0.824 to 0.866 |
| PR-AUC (a random guess scores 0.265) | 0.658 | 0.605 to 0.706 |
| Brier score | 0.136 | 0.125 to 0.146 |
| Cost, model at 0.198 | 946 | 872 to 1,026 |
| Cost, flag everyone | 1,409 | none (it is the number of customers) |
| Cost, flag nobody | 1,870 | 1,700 to 2,035 |
| Saved against flagging everyone | 463 | 383 to 537 |
| Saved against flagging nobody | 924 | 781 to 1,063 |

At the threshold: 681 customers flagged (48%), 321 true positives, 360 false positives, 53 missed churners, 675 true negatives. Precision 0.471, recall 0.858.

## Customer segments

Using out-of-fold churn probability and average monthly revenue, I split all 7,043 customers into four action segments. Each customer was scored by a model that had not seen them in training.

| Segment | Customers | Actual churn rate | Average predicted |
|---|---|---|---|
| Save now | 2,217 | 0.509 | 0.513 |
| Cheap offer | 1,233 | 0.401 | 0.405 |
| Protect | 1,307 | 0.084 | 0.075 |
| Monitor | 2,286 | 0.060 | 0.059 |

Predicted and actual churn rates agree closely in every segment (within one percentage point).

## Limitations

- **One random split, one snapshot.** There are no dates in the data, so I could not test how the model behaves over time, and I have no rule for when to retrain that I have back-tested.
- **The test set was not unseen across the whole project.** I used the same split in my first, leaky evaluation (held-out ROC-AUC 0.816 for that earlier model). In this pass I made every choice on the training data and scored the test set once, but I had seen the split before.
- **The costs are assumed.** The ratio of 1 to 5 is my assumption. The rule also assumes that an offer always keeps a customer who would have left, that an offer costs the same for every customer, and that losing any customer costs the same. A customer paying 20 a month and one paying 110 get the same threshold. The segments use revenue, but the threshold does not.
- **The test set is small.** 1,409 customers and 374 churners, which is why I report ranges.
- **Public dataset.** It may not look like any real operator's customers.

## Not assessed

- **Fairness.** The model uses `gender`, `SeniorCitizen`, `Partner` and `Dependents`. I have not checked whether its error rates differ across these groups, and I have not decided whether those columns should be inputs at all.
- **Drift and monitoring.** There is no drift check. A sensible rule would watch the gap between predicted and actual churn once outcomes are known. That is a proposal. I have not tested it.

## Reproduce

```
python -m pytest tests -q
python scripts/churn_test_range.py
```

The notebook `notebooks/04_rigour_pass.ipynb` has the full evaluation, and `src/evaluation.py` holds the cost rule with its tests.
