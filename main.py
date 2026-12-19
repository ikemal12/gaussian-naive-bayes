import numpy as np
import csv

X, y = [], []
labels = {"Iris-setosa": 0, "Iris-versicolor": 1, "Iris-virginica": 2}

with open("data/iris.data", "r") as f:
    reader = csv.reader(f)
    for row in reader:
        if not row:
            continue
        X.append(list(map(float, row[:-1])))
        y.append(labels[row[-1]])

X = np.array(X, dtype=float)
y = np.array(y, dtype=int)

np.random.seed(42)

# shuffle 
indices = np.random.permutation(len(X))
X = X[indices]
y = y[indices]

# split 
split_index = int(0.8 * len(X))
X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]