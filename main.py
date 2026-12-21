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

class GaussianNaiveBayes:
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing
        self.classes = None
        self.priors = None
        self.means = None
        self.variances = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.classes = np.unique(y)
        n_classes = len(self.classes)

        self.priors = np.zeros(n_classes)
        self.means = np.zeros((n_classes, n_features))
        self.variances = np.zeros((n_classes, n_features))

        for idx, c in enumerate(self.classes):
            X_c = X[y == c]
            self.priors[idx] = X_c.shape[0] / n_samples
            self.means[idx, :] = np.mean(X_c, axis=0)
            self.variances[idx, :] = np.var(X_c, axis=0) + self.var_smoothing

        return self

    def log_gaussian_pdf(self, X, mean, var):
        g = 1 / np.sqrt(2*np.pi*var) * np.exp(-((X - mean)**2) / (2*var))
        return np.log(g)

    def predict(self, X):
        log_probs = np.zeros((X.shape[0], len(self.classes)))
        for idx, c in enumerate(self.classes):
            mean = self.means[idx]
            var = self.variances[idx]
            log_prior = np.log(self.priors[idx])
            log_likelihood = np.sum(self.log_gaussian_pdf(X, mean, var), axis=1)
            log_probs[:, idx] = log_prior + log_likelihood

        return np.argmax(log_probs, axis=1)

model = GaussianNaiveBayes()
model.fit(X_train, y_train)
print(model.priors)
print(model.means)
print(model.variances)
preds = model.predict(X_test)
print(np.mean(preds == y_test))