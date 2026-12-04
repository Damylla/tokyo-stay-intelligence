# Tokyo Stay Intelligence

## Model Explainability Report

### Model

Tuned XGBoost regression model with a
log1p-transformed target.

### Explainability Methodology

- SHAP TreeExplainer
- Tree-path-dependent feature perturbation
- 1,000 sampled holdout listings
- 189 transformed features
- 21 engineered source features
- No additional model training

### Global Feature Importance

Most influential transformed feature:
numerical__accommodates

Mean absolute SHAP value:
0.12447

Most influential engineered source feature:
capacity_amenities_interaction

### Feature Engineering Contributions

Engineered features account for
42.37% of normalized
mean absolute SHAP importance.

Five of the seven leading transformed SHAP
features are engineered features.

### Importance Method Comparison

Spearman rank correlation:
0.9276

Top 10 feature overlap:
5/10

### Learned Model Relationships

- Higher guest capacity generally increases predictions.
- Greater bedroom counts contribute positively.
- Proximity to selected landmarks contributes positively.
- Capacity-amenities interaction is influential.
- Longer minimum stays generally contribute negatively.

### Local Explainability

Three diagnostic prediction cases were examined.

The largest prediction error involved an
unusually high recorded price that was not
obviously supported by available listing attributes.

Potential data quality issues remain unverified.

### Limitations

- SHAP values explain model behavior, not causality.
- Contributions are additive on the log1p scale.
- Correlated features may share attribution.
- Engineered feature importance does not establish
  incremental predictive improvement.
- Local explanations cannot validate recorded prices.
- Global explanations are based on a sample.

### Conclusion

The model relies substantially on capacity,
location, and engineered listing characteristics.

Explainability improves transparency but does
not eliminate the model's predictive limitations.

### Next Phase

Interactive Streamlit Application.
