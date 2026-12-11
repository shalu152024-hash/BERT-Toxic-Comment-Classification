# BERT Toxic Comment Classification

This project classifies Wikipedia comments as Toxic or Non-Toxic using BERT model.

## Dataset
- Original dataset: 1,00,000+ comments
- After removing duplicates and null values: 94,075 comments
- Train: 56,111 | Validation: 18,810 | Test: 18,934

## Model
- Model: BERT-base-uncased
- Framework: PyTorch + Hugging Face
- GPU: NVIDIA DGX

## Results
- Accuracy: 99% (0.99)
- Precision: 97.19%
- Recall: 94.22%
- F1-Score: 95.68%
- ROC AUC: 99.80%

## Files
- Bert_Classification.py - Main code for training and evaluation

## Author
Shalini Kumari - M.Sc Computer Science
GitHub: github.com/shalu152024-hash


## Results with Proof

### Accuracy Curve
![Accuracy](Results/accuracy_curve.png)

### F1 Curve
![F1 Curve](Results/f1_curve.png)

### Loss Curve
![Loss Curve](Results/loss_curve.png)

### Metrics + Confusion Matrix
![Metrics](Results/metrics_plot.png)

### Precision Recall Curve
![PR Curve](Results/precision_recall_curve.png)

### F1 vs Threshold
![F1 Threshold](Results/f1_threshold_curve.png)

### Precision Recall vs Threshold
![PR Threshold](Results/precision_recall_threshold_curve.png)
