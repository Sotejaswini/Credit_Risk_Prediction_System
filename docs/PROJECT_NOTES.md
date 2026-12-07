# Project notes

## Target
`loan_status`: 1 = default, 0 = non-default.

## Metrics
- ROC-AUC: ranking ability across thresholds.
- Gini: `2 * ROC-AUC - 1`.
- KS: maximum separation between predicted-score distributions for default and non-default observations.
- Precision / Recall / F1: calculated at the demonstration threshold of 0.50.

## Limitations
This public dataset and baseline pipeline are educational. A production credit model requires point-in-time data controls, leakage review, out-of-time validation, calibration, fairness and adverse-action review, governance approval, monitoring, and security controls.
