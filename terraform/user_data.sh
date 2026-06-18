#!/bin/bash
exec > >(tee /var/log/user-data.log|logger -t user-data -s 2>/dev/console) 2>&1
echo "Starting user_data setup for CPU LightGBM benchmark"

dnf update -y
dnf install -y python3 python3-pip gcc python3-devel

pip3 install --upgrade pip
pip3 install lightgbm scikit-learn pandas numpy kaggle

mkdir -p /opt/ml-benchmark
cat > /opt/ml-benchmark/benchmark.py << 'PYEOF'
import json, time, os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, recall_score

DATA = "/opt/ml-benchmark/creditcard.csv"
if not os.path.exists(DATA):
    raise SystemExit(f"Missing dataset at {DATA}. Upload creditcard.csv into /opt/ml-benchmark/ first.")

results = {}

t0 = time.time()
df = pd.read_csv(DATA)
results["data_rows"] = int(len(df))
results["data_cols"] = int(df.shape[1])
results["data_load_time_sec"] = round(time.time() - t0, 3)

X = df.drop("Class", axis=1).values
y = df["Class"].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

params = dict(
    objective="binary",
    metric="auc",
    learning_rate=0.05,
    num_leaves=64,
    max_depth=-1,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=5,
    verbose=-1,
    n_jobs=8,
)

t0 = time.time()
train_data = lgb.Dataset(X_train, label=y_train)
model = lgb.train(params, train_data, num_boost_round=500)
results["training_time_sec"] = round(time.time() - t0, 3)
results["best_iteration"] = int(model.best_iteration)

t0 = time.time()
y_prob = model.predict(X_test)
results["inference_1000_rows_sec"] = round(time.time() - t0, 3)
results["inference_throughput_rows_per_sec"] = round(len(X_test) / max(results["inference_1000_rows_sec"], 1e-9), 2)

y_pred = (y_prob >= 0.5).astype(int)
results["auc_roc"] = round(roc_auc_score(y_test, y_prob), 6)
results["accuracy"] = round(accuracy_score(y_test, y_pred), 6)
results["f1_score"] = round(f1_score(y_test, y_pred), 6)
results["precision"] = round(precision_score(y_test, y_pred), 6)
results["recall"] = round(recall_score(y_test, y_pred), 6)

t0 = time.time()
_ = model.predict(X_test[:1].reshape(1, -1))
results["inference_1_row_latency_sec"] = round(time.time() - t0, 6)

with open("/opt/ml-benchmark/benchmark_result.json", "w") as f:
    json.dump(results, f, indent=2)

print("=== BENCHMARK RESULTS ===")
for k, v in results.items():
    print(f"{k}: {v}")
PYEOF

chown -R ec2-user:ec2-user /opt/ml-benchmark
echo "user_data finished"