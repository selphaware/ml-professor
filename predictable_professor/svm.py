"""The `svm` family: scikit-learn's support vector machines, `SVC` and `SVR` (spec 4.1.3).

Three things are the tool's own. A fit handed more than `max_rows` rows uses that many, drawn
at random, because its time grows with the square of the rows or faster. A regression's target
is put on a spread of 1 over the rows of the fit. And a classification's scores, which are no
probabilities, are put on a scale of 0 to 1 in the machine's own order.
"""
import numpy as np

CLASSIFICATION = "classification"
FEWEST_OF_A_CLASS = 10      # rows of each class a draw keeps, or all there are
_BLOCK = 4_000_000          # numbers of one block of kernel values
_NOT_HANDED_ON = ("max_rows", "gamma", "max_iter")


def drawn_rows(n_rows, max_rows, seed, codes=None):
    """The positions of the rows one fit uses, in increasing order: all of them, or
    `max_rows` drawn at random; with `codes`, each class's own share of `max_rows`, rounded
    down, and never fewer than ten of its rows, or all it has."""
    if n_rows <= max_rows:
        return np.arange(n_rows)
    rng = np.random.default_rng(int(seed))
    if codes is None:
        return np.sort(rng.permutation(n_rows)[:max_rows])
    kept = []
    for code in np.unique(codes):
        rows = np.flatnonzero(codes == code)
        share = max(max_rows * len(rows) // n_rows, min(FEWEST_OF_A_CLASS, len(rows)))
        kept.append(rng.permutation(rows)[:share])
    return np.sort(np.concatenate(kept))


def scale_gamma(gamma, matrix):
    """`gamma` as a number: "scale" is 1 / (columns x their variance), "auto" 1 / columns."""
    if gamma == "scale":
        variance = float(matrix.var())
        return 1.0 / (matrix.shape[1] * variance) if variance != 0 else 1.0
    return 1.0 / matrix.shape[1] if gamma == "auto" else float(gamma)


class SupportVectors:
    """One support vector machine. `rows_left_out` counts the rows of the last fit it did not
    use; `stopped_at_cap` says whether that fit ended at its own `max_iter`, libsvm's ten
    million steps unless the caller sets another."""

    def __init__(self, task, params, seed):
        self.task = task
        self.params = dict(params)
        self.seed = seed

    def _machine(self):
        from sklearn.svm import SVC, SVR

        given = {name: value for name, value in self.params.items()
                 if name not in _NOT_HANDED_ON}
        cap = self.params.get("max_iter")
        return (SVC if self.task == CLASSIFICATION else SVR)(
            gamma=self.gamma_, max_iter=-1 if cap is None else cap, **given)

    def fit(self, X, y):
        matrix, target = np.asarray(X, dtype=float), np.asarray(y)
        classify = self.task == CLASSIFICATION
        rows = drawn_rows(len(matrix), self.params["max_rows"], self.seed,
                          target if classify else None)
        self.rows_left_out = len(matrix) - len(rows)
        matrix, target = matrix[rows], target[rows]
        if not classify:
            target = target.astype(float)
            self.mean_ = float(np.mean(target))
            self.scale_ = float(np.std(target)) or 1.0
            target = (target - self.mean_) / self.scale_
        self.gamma_ = scale_gamma(self.params["gamma"], matrix)
        machine = self._machine().fit(matrix, target)
        self.stopped_at_cap = bool(machine.fit_status_)
        self.vectors_ = np.asarray(machine.support_vectors_, dtype=float)
        self.weights_ = np.asarray(machine.dual_coef_, dtype=float)
        self.constants_ = np.asarray(machine.intercept_, dtype=float).reshape(-1)
        self.counts_ = np.asarray(machine.n_support_) if classify else None
        return self

    def _kernel(self, matrix):
        from sklearn.metrics.pairwise import pairwise_kernels

        if len(self.vectors_) == 0:         # no row was off by more than epsilon: a constant
            return np.zeros((len(matrix), 0))
        more = {"linear": (), "rbf": ("gamma",), "sigmoid": ("gamma", "coef0"),
                "poly": ("gamma", "degree", "coef0")}[self.params["kernel"]]
        values = {"gamma": self.gamma_, "degree": self.params.get("degree"),
                  "coef0": self.params.get("coef0")}
        return pairwise_kernels(matrix, self.vectors_, metric=self.params["kernel"],
                                **{name: values[name] for name in more})

    def _in_blocks(self, X, read):
        """`read` of the kernel's rows, a block at a time, so that no large table is held."""
        matrix = np.asarray(X, dtype=float)
        rows = max(1, _BLOCK // max(1, len(self.vectors_)))
        return np.concatenate([read(self._kernel(matrix[at:at + rows]))
                               for at in range(0, len(matrix), rows)])

    def scores(self, X):
        """scikit-learn's `decision_function`: one score for each row, or with three classes or
        more one for each class, from its votes over the pairs of classes."""
        if len(self.weights_) == 1 and (self.counts_ is None or len(self.counts_) == 2):
            return self._in_blocks(X, lambda k: k @ self.weights_[0] + self.constants_[0])
        return self._in_blocks(X, self._votes)

    def _votes(self, kernel):
        n_classes = len(self.counts_)
        ends = np.concatenate([[0], np.cumsum(self.counts_)])
        votes = np.zeros((len(kernel), n_classes))
        sums = np.zeros((len(kernel), n_classes))
        pair = 0
        for i in range(n_classes):
            of_i = slice(ends[i], ends[i + 1])
            for j in range(i + 1, n_classes):
                of_j = slice(ends[j], ends[j + 1])
                score = (kernel[:, of_i] @ self.weights_[j - 1, of_i]
                         + kernel[:, of_j] @ self.weights_[i, of_j] + self.constants_[pair])
                votes[:, i] += score >= 0
                votes[:, j] += score < 0
                sums[:, i] += score
                sums[:, j] -= score
                pair += 1
        return votes + sums / (3 * (np.abs(sums) + 1))

    def predict_proba(self, X):
        """The scores on a scale of 0 to 1. Two classes: one half where the machine changes its
        answer, and nearer to 0 or 1 the further from there, never in another order. More: the
        classes' scores as shares that add up to 1. They are not probabilities."""
        scores = self.scores(X)
        if scores.ndim == 1:
            positive = 0.5 * (1.0 + scores / (1.0 + np.abs(scores)))
            return np.column_stack([1.0 - positive, positive])
        shares = np.exp(scores - scores.max(axis=1, keepdims=True))
        return shares / shares.sum(axis=1, keepdims=True)

    def predict(self, X):
        """A regression's predictions, on the target's own scale."""
        return self.scores(X) * self.scale_ + self.mean_


__all__ = ["SupportVectors", "drawn_rows", "scale_gamma"]
