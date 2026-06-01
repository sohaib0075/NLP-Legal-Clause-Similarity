# ⚖️ Legal Clause Similarity Detection

> **CS452 Assignment 2** | Sohaib Shahzad (22I-2034)

A deep learning system for detecting semantic similarity between legal clauses using Siamese neural network architectures. The system helps with contract analysis, case law retrieval, and legal document comparison by identifying when two clauses convey the same legal meaning — even when their wording differs.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Models](#models)
- [Results](#results)
- [Evaluation Metrics](#evaluation-metrics)
- [Qualitative Analysis](#qualitative-analysis)
- [Installation](#installation)
- [Usage](#usage)
- [Future Work](#future-work)

---

## Overview

Legal documents use highly formal, structured language with complex terminology. The same legal principle can be expressed in multiple ways across different laws, contracts, or jurisdictions. This project trains and evaluates two baseline Siamese neural network architectures to automatically identify semantically similar legal clauses.

**Task:** Binary classification — given a pair of legal clauses, predict whether they are *Similar* or *Not Similar*.

---

## Dataset

**Source:** [Legal Clause Dataset (Kaggle)](https://www.kaggle.com)

| Statistic | Value |
|-----------|-------|
| Total Clauses | 150,881 |
| Total Categories | 395 |
| Fields | `clause_text`, `clause_type`, `category` |
| Total Pairs Generated | 20,000 (10,000 positive + 10,000 negative) |

### Dataset Splits

| Split | Pairs | Percentage | Balance |
|-------|-------|------------|---------|
| Training | 14,008 | 70% | 50/50 |
| Validation | 2,992 | 15% | 50/50 |
| Test | 3,000 | 15% | 50/50 |

### Preprocessing Pipeline

1. Load and combine all 395 CSV files
2. Clean text (lowercase, remove special characters, normalize whitespace)
3. Generate balanced positive/negative pairs
   - **Positive pairs:** Clauses from the same category
   - **Negative pairs:** Clauses from different categories
4. Tokenize using a vocabulary of the 10,000 most frequent words
5. Pad sequences to max length of 100 tokens
6. Stratified train/validation/test split

---

## Models

### Model 1: BiLSTM Siamese Network

```
Input Layer (2 branches for clause pairs)
    ↓
Shared Embedding Layer (vocab_size × 128)
    ↓
Shared Bidirectional LSTM (64 units/direction = 128 total)
    ↓
Absolute Difference Layer
    ↓
Dense (64 units, ReLU) → Dropout (0.3)
    ↓
Dense (32 units, ReLU) → Dropout (0.3)
    ↓
Output (1 unit, Sigmoid)
```

| Parameter | Value |
|-----------|-------|
| Total Parameters | 1,389,185 |
| Embedding Dimension | 128 |
| LSTM Units | 64 bidirectional (128 total output) |
| Max Sequence Length | 100 tokens |
| Vocabulary Size | 10,000 |

**Why BiLSTM?** Legal text has strong sequential dependencies. Bidirectional context captures both forward and backward linguistic relationships, and the shared-weight Siamese setup ensures consistent encoding of both clauses.

---

### Model 2: CNN + Attention Siamese Network

```
Input Layer (2 branches for clause pairs)
    ↓
Shared Embedding Layer (vocab_size × 128)
    ↓
Parallel CNN Layers:
  Conv1D (kernel=3, filters=64)
  Conv1D (kernel=4, filters=64)
  Conv1D (kernel=5, filters=64)
    ↓
Concatenation → Attention (Multiplicative + Softmax) → Global Max Pooling
    ↓
Feature Combination: [enc1, enc2, |enc1−enc2|, enc1×enc2]
    ↓
Dense (128 units, ReLU) → Dropout (0.4)
    ↓
Dense (64 units, ReLU) → Dropout (0.3)
    ↓
Output (1 unit, Sigmoid)
```

| Parameter | Value |
|-----------|-------|
| Total Parameters | 1,584,131 |
| Embedding Dimension | 128 |
| CNN Filters | 64 per kernel size |
| Kernel Sizes | 3, 4, 5 |
| Max Sequence Length | 100 tokens |
| Vocabulary Size | 10,000 |

**Why CNN + Attention?** CNNs efficiently capture local n-gram patterns at multiple scales. The attention mechanism focuses on the most legally significant words/phrases, and concatenating multiple similarity features (difference, product) provides a richer comparison signal.

### Training Configuration (both models)

| Setting | Value |
|---------|-------|
| Optimizer | Adam (lr=0.001) |
| Loss Function | Binary Crossentropy |
| Batch Size | 64 |
| Max Epochs | 20 |
| Early Stopping | Patience = 5 (monitor val loss) |
| LR Reduction | Factor = 0.5, Patience = 3 |

---

## Results

### Test Set Performance (3,000 pairs)

| Metric | BiLSTM | CNN+Attention |
|--------|--------|---------------|
| **Accuracy** | **0.7407** | 0.5823 |
| **Precision** | **0.7101** | 0.5687 |
| **Recall** | **0.8133** | 0.6813 |
| **F1-Score** | **0.7582** | 0.6200 |
| **ROC-AUC** | **0.8571** | 0.6230 |
| Training Time | 0.85 min | 0.61 min |
| Parameters | 1,389,185 | 1,584,131 |

🏆 **Winner: BiLSTM Siamese Network** — superior on all metrics.

### Confusion Matrices

**BiLSTM**

|  | Predicted Not Similar | Predicted Similar |
|--|----------------------|-------------------|
| **Actual Not Similar** | 1002 (TN) | 498 (FP) |
| **Actual Similar** | 280 (FN) | 1220 (TP) |

- Specificity: 66.8% | Sensitivity (Recall): 81.3%

**CNN + Attention**

|  | Predicted Not Similar | Predicted Similar |
|--|----------------------|-------------------|
| **Actual Not Similar** | 725 (TN) | 775 (FP) |
| **Actual Similar** | 478 (FN) | 1022 (TP) |

- Specificity: 48.3% | Sensitivity (Recall): 68.1%

### Performance Gap Summary

| Metric | Improvement (BiLSTM vs CNN) |
|--------|-----------------------------|
| Accuracy | +27.2% |
| ROC-AUC | +37.6% |
| F1-Score | +22.3% |

---

## Evaluation Metrics

### Why These Metrics?

| Metric | Role | Threshold |
|--------|------|-----------|
| **F1-Score** | Primary — balances precision and recall; both error types are costly in legal work | ≥ 0.75 |
| **ROC-AUC** | Threshold-independent ranking quality; enables deployment tuning | ≥ 0.85 |
| **Precision** | Minimizes false alarms sent to lawyers for review | ≥ 0.70 |
| **Recall** | Ensures similar clauses are not missed (incomplete legal research) | ≥ 0.70 |

### Deployment Decision

| Model | Status | Reason |
|-------|--------|--------|
| ✅ BiLSTM Siamese | **Approved** | Meets all production thresholds |
| ❌ CNN+Attention | **Rejected** | F1 (0.62) and AUC (0.62) below minimum |

### Threshold Tuning by Use Case

| Use Case | Target Precision | Target Recall |
|----------|-----------------|---------------|
| Contract Review | ≥ 0.60 | ≥ 0.85 |
| Automated Matching | ≥ 0.80 | ≥ 0.60 |
| Production Default | ≥ 0.70 | ≥ 0.70 |

---

## Qualitative Analysis

### True Positive Examples (BiLSTM correctly predicted similar)

**Investment Company Clauses** — Confidence: 0.92
> Both clauses restrict parties from becoming investment companies, despite different phrasing and contexts.

**Termination Clauses** — Confidence: 0.88
> Both concern termination conditions (mutual consent vs. 30-day notice) — same topic, different methods.

**Confidentiality Clauses** — Confidence: 0.85
> Model correctly equated "keep confidential" with "maintain confidentiality of proprietary data."

### False Positive Examples (error analysis)

**Non-Disparagement vs. Underwriter Details** — Confidence: 0.58 *(low — model uncertain)*
> Model confused by shared corporate terminology. Recommend threshold > 0.60 and improved preprocessing for tabular financial data.

**Waiver vs. Indemnification** — Confidence: 0.57 *(very low)*
> Similar formal legal sentence structure caused confusion. Both contain overlapping rights/liabilities vocabulary.

---

## Installation

```bash
git clone https://github.com/<your-username>/legal-clause-similarity.git
cd legal-clause-similarity
pip install -r requirements.txt
```

**Dependencies:**

```
tensorflow>=2.10
numpy
pandas
scikit-learn
matplotlib
```

---

## Usage

### Preprocessing & Pair Generation

```python
python preprocess.py --data_dir ./data --max_len 100 --vocab_size 10000
```

### Training

```python
# Train BiLSTM Siamese Network
python train.py --model bilstm --epochs 20 --batch_size 64

# Train CNN+Attention Siamese Network
python train.py --model cnn_attention --epochs 20 --batch_size 64
```

### Evaluation

```python
python evaluate.py --model bilstm --checkpoint ./checkpoints/bilstm_best.h5
```

### Inference

```python
from model import SiameseModel

model = SiameseModel.load("./checkpoints/bilstm_best.h5")
clause1 = "investment company. neither bermuda holdco nor any of its subsidiaries..."
clause2 = "investment company. no loan party shall become an investment company..."

similarity, confidence = model.predict(clause1, clause2)
print(f"Similar: {similarity} | Confidence: {confidence:.2f}")
```

---

## Future Work

- **Pre-trained Language Models:** Fine-tune BERT or Legal-BERT for better legal language understanding
- **Ensemble Methods:** Combine BiLSTM with other architectures
- **Data Expansion:** Add multi-jurisdictional clauses and hard negative examples
- **Feature Engineering:** Incorporate clause type embeddings and legal NER
- **Production Monitoring:** User feedback loop, A/B testing with legal professionals, drift detection

---

## Project Info

| Field | Detail |
|-------|--------|
| Course | CS452 |
| Assignment | A2 |
| Student | Sohaib Shahzad |
| Roll No. | 22I-2034 |
| Task | Legal Clause Similarity Detection |
| Best Model | BiLSTM Siamese Network |
| Best F1 | 0.7582 |
| Best AUC | 0.8571 |
