# Tokyo Stay Intelligence

## Model Evaluation Report

### Selected Model

Tuned XGBoost with log-transformed target.

### Evaluation Framework

- Training listings: 26,946
- Holdout listings: 6,635
- Host-aware data splitting
- Five-fold group-aware cross-validation
- Frozen model parameters during holdout evaluation

### Holdout Performance

| Metric | Value |
|---|---:|
| MAE | 10,084.01 |
| RMSE | 49,617.24 |
| Median Absolute Error | 4,429.81 |
| R-squared | 0.0598 |
| Mean Residual | 4,553.21 |
| Baseline Improvement | 29.34% |

### Error Concentration

The Extreme Luxury segment contains
63 listings,
representing 0.95%
of the holdout dataset.

This segment contributes
93.64%
of total squared prediction error.

### Business Interpretation

The model provides a useful exploratory pricing
benchmark but has substantial limitations
for extreme prices and underrepresented room types.

### Limitations

- Limited explained price variance
- Systematic underprediction of extreme prices
- Unequal representation across accommodation types
- Potential extreme-price data quality issues
- Exploratory analysis conducted before final splitting
- Advertised prices do not represent realized revenue

### Conclusion

The model outperforms the median-based baseline,
but prediction reliability varies across market segments.

The complete holdout results remain the primary
performance benchmark. Sensitivity analyses are
diagnostic and do not replace the full evaluation.

### Next Steps

- Explainable AI using SHAP
- Interactive Streamlit application
- Final project documentation
