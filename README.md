# Customer Churn Prediction — Neural Network (Beginner Guide)

This project uses a neural network to predict whether a telecom customer will leave (churn) or stay.

---

## What You Need to Run This

```bash
pip install torch pandas scikit-learn matplotlib seaborn
```

Then open the notebook:
```bash
jupyter notebook churn_nn_beginner.ipynb
```

---

## What's in the Notebook (Step by Step)

| Step | What it does |
|------|-------------|
| 1 | Import libraries |
| 2 | Load and clean the CSV |
| 3 | Split into train / val / test |
| 4 | Scale the features (important for neural networks!) |
| 5 | Build the neural network (`ChurnNet`) |
| 6 | Set up the loss function, optimizer, and data loader |
| 7 | Train the network — watch the loss go down |
| 8 | Plot the training and validation loss curves |
| 9 | Run 5 experiments, one change at a time |
| 10 | Final test set evaluation + confusion matrix |

---

## The Neural Network Architecture

```
Input (30 features)
    ↓
Linear layer: 30 → 128 neurons
ReLU activation
Dropout (30% of neurons turned off randomly)
    ↓
Linear layer: 128 → 64 neurons
ReLU activation
Dropout
    ↓
Output: 64 → 1 (churn probability)
```

---

## The 5 Experiments

| # | What We Changed | Why |
|---|----------------|-----|
| 1 | Default settings | Starting point |
| 2 | Learning rate → 0.01 (higher) | Too high = loss bounces around |
| 3 | Learning rate → 0.0001 (lower) | Too low = trains very slowly |
| 4 | 3 hidden layers instead of 2 | Does more depth help? |
| 5 | Dropout = 0.5 (more regularization) | Prevents overfitting |

**Rule**: change one thing at a time, otherwise you can't tell what caused the result.

---

## Results (from the base model)

```
Test Accuracy : 0.754
Test F1 Score : 0.623
Test ROC-AUC  : 0.827
```

---

## Glossary (Plain English)

**Epoch** — one complete pass through all training data  
**Batch** — a small chunk of data (e.g. 64 rows) the model trains on at once  
**Loss** — a number measuring how wrong the model is (lower = better)  
**Learning rate** — how big a step the model takes when updating itself  
**Dropout** — randomly turns off neurons during training to prevent memorisation  
**Overfitting** — when the model memorises training data but fails on new data  
**ReLU** — a simple activation function: output = max(0, input)  
**Confusion matrix** — a table showing what kinds of mistakes the model makes  
**ROC-AUC** — a score from 0–1 measuring how well the model ranks positive vs negative cases (higher = better; 0.5 = random guessing)
