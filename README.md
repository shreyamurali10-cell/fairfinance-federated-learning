# FairFinance — Federated Learning Simulation

A beginner-friendly simulation of Federated Averaging (FedAvg) for a binary classification task using synthetic financial-like data. The demo illustrates how several simulated clients can train locally and share model parameters instead of pooling raw training data.

## What it demonstrates
- Synthetic data generation (no personal or banking data)
- A simple non-IID client split
- Local logistic-regression training using NumPy gradient descent
- FedAvg weighted parameter aggregation
- Held-out evaluation: accuracy, precision, recall, and F1

## Run
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python federated_demo.py
```

## Architecture
1. Generate synthetic samples and labels.
2. Split the training data among simulated clients.
3. Each client performs local gradient-descent training.
4. The server aggregates parameters weighted by client dataset size.
5. Evaluate the aggregated model on a held-out test set.

## Important limitations
This is an educational simulation, not a banking or credit-scoring application. It does **not** implement encryption, secure aggregation, differential privacy, legal compliance, or a fairness audit. It should not be used for financial decisions.

## Future work
- Add fairness metrics and subgroup analysis
- Compare FedAvg with centralized training
- Implement secure aggregation / differential privacy in a research prototype
- Add client dropout and communication-cost measurements
- Add a dashboard for round-by-round metrics

## Tech stack
Python, NumPy, Scikit-learn.
