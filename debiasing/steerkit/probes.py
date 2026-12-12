"""Linear probes."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class SpanLogisticRegression:
    """L2 logistic regression on standardised activations, fitted in the span of the training rows.

    With an L2 penalty the optimal weight vector always lies in the span of the training points (representer theorem),
    so we fit on coordinates in an orthonormal basis Q of that span (at most n_train dimensions instead of d),
    then map the weights back to all d dimensions: coef_ = w_r @ Q.T. Predictions use those full-dimensional weights
    on the full test activations, so this is the same classifier as fitting directly in d dimensions, just faster.
    """
    def __init__(self, C=1.0, max_iter=3000, tol=1e-6):
        self.C, self.max_iter, self.tol = C, max_iter, tol

    def fit(self, X, y):
        self.scaler_ = StandardScaler().fit(X)
        Z = self.scaler_.transform(X).astype(np.float64)
        _, S, Vt = np.linalg.svd(Z, full_matrices=False)
        Q = Vt[S > S[0] * 1e-10].T                                   # d x r, orthonormal basis of the training rows' span
        self.lr_ = LogisticRegression(alpha=1 / self.C, class_weight="balanced", max_iter=self.max_iter, tol=self.tol).fit(Z @ Q, y)
        self.classes_ = self.lr_.classes_
        self.coef_ = self.lr_.coef_ @ Q.T                            # back to the full standardised space: (classes or 1) x d
        self.intercept_ = self.lr_.intercept_
        self.rank_ = Q.shape[1]
        return self

    def decision_function(self, X):
        D = self.scaler_.transform(X) @ self.coef_.T + self.intercept_
        return D.ravel() if D.shape[1] == 1 else D

    def predict(self, X):
        D = self.decision_function(X)
        return self.classes_[(D > 0).astype(int)] if D.ndim == 1 else self.classes_[D.argmax(1)]

    def raw_coef(self):
        """Weights in raw activation units (undoing the standardisation): a direction usable on un-scaled hidden states."""
        return self.coef_ / self.scaler_.scale_
