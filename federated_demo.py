"""Educational FedAvg simulation using synthetic financial-like data."""
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 7

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

def make_synthetic_data(n=2400, seed=SEED):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    # Synthetic target; features are intentionally generic and not real financial records.
    logits = 0.8*X[:, 0] - 0.65*X[:, 1] + 0.45*X[:, 2] + 0.25*X[:, 3] - 0.35*X[:, 4]
    p = sigmoid(logits)
    y = (rng.random(n) < p).astype(int)
    return X, y

def split_clients(X, y, n_clients=5, seed=SEED):
    """Create clients with different feature distributions (simple non-IID simulation)."""
    rng = np.random.default_rng(seed)
    order = np.argsort(X[:, 0])  # clients receive different slices
    chunks = np.array_split(order, n_clients)
    clients = []
    for idx in chunks:
        # shuffle within each client for training batches
        idx = rng.permutation(idx)
        clients.append((X[idx], y[idx]))
    return clients

def train_logistic(X, y, w=None, b=0.0, epochs=15, lr=0.08):
    if w is None: w = np.zeros(X.shape[1], dtype=float)
    w = w.copy()
    b = float(b)
    for _ in range(epochs):
        p = sigmoid(X @ w + b)
        dw = (X.T @ (p-y)) / len(y)
        db = np.mean(p-y)
        w -= lr * dw
        b -= lr * db
    return w, b

def evaluate(X, y, w, b):
    preds = (sigmoid(X @ w + b) >= .5).astype(int)
    return {"accuracy": accuracy_score(y, preds), "precision": precision_score(y, preds, zero_division=0),
            "recall": recall_score(y, preds, zero_division=0), "f1": f1_score(y, preds, zero_division=0)}

def fedavg(clients, rounds=25, local_epochs=8, lr=.08):
    n_features = clients[0][0].shape[1]
    global_w = np.zeros(n_features)
    global_b = 0.0
    for round_num in range(rounds):
        local_models = []
        for Xc, yc in clients:
            local_w, local_b = train_logistic(Xc, yc, global_w, global_b, epochs=local_epochs, lr=lr)
            local_models.append((local_w, local_b, len(yc)))
        total = sum(size for _, _, size in local_models)
        global_w = sum(w*size for w, _, size in local_models) / total
        global_b = sum(b*size for _, b, size in local_models) / total
        if (round_num + 1) % 5 == 0:
            print(f"Round {round_num+1:02d}/{rounds} completed")
    return global_w, global_b

def main():
    X, y = make_synthetic_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.25, random_state=SEED, stratify=y)
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
    clients = split_clients(X_train, y_train, n_clients=5)
    w, b = fedavg(clients)
    print("Federated Average (FedAvg) evaluation on held-out test set:")
    for metric, value in evaluate(X_test, y_test, w, b).items():
        print(f"{metric:>10}: {value:.3f}")
    print("\nThis is a toy simulation. It does not implement encryption, secure aggregation, differential privacy, or a production banking system.")

if __name__ == "__main__":
    main()
