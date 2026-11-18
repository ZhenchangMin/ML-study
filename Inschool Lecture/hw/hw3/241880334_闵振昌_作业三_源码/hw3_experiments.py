from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.datasets import load_iris, make_moons
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ASSETS = Path(__file__).resolve().parent / "assets"
SEED = 42


class IrisNetwork:
    def __init__(self, width, seed):
        rng = np.random.default_rng(seed)

        def xavier(n_in, n_out):
            bound = np.sqrt(6 / (n_in + n_out))
            return rng.uniform(-bound, bound, (n_in, n_out))

        self.w1, self.b1 = xavier(4, width), np.zeros(width)
        self.w2, self.b2 = xavier(width, 3), np.zeros(3)

    def forward(self, x):
        z1 = x @ self.w1 + self.b1
        h = np.maximum(z1, 0)
        z2 = h @ self.w2 + self.b2
        shifted = z2 - z2.max(axis=1, keepdims=True)
        log_p = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        return z1, h, log_p

    def loss_and_accuracy(self, x, y):
        _, _, log_p = self.forward(x)
        loss = -(y * log_p).sum(axis=1).mean()
        accuracy = np.mean(log_p.argmax(axis=1) == y.argmax(axis=1))
        return float(loss), float(accuracy)

    def gradients(self, x, y):
        z1, h, log_p = self.forward(x)
        dz2 = (np.exp(log_p) - y) / len(x)
        dz1 = (dz2 @ self.w2.T) * (z1 > 0)
        return x.T @ dz1, dz1.sum(axis=0), h.T @ dz2, dz2.sum(axis=0)

    def fit(self, x, y, learning_rate, epochs=200, batch_size=16):
        shuffle = np.random.default_rng(SEED + 1)
        history = []
        for _ in range(epochs):
            order = shuffle.permutation(len(x))
            for start in range(0, len(x), batch_size):
                batch = order[start:start + batch_size]
                dw1, db1, dw2, db2 = self.gradients(x[batch], y[batch])
                self.w1 -= learning_rate * dw1
                self.b1 -= learning_rate * db1
                self.w2 -= learning_rate * dw2
                self.b2 -= learning_rate * db2
            history.append(self.loss_and_accuracy(x, y))
        return np.asarray(history)


def entropy(p):
    p = np.clip(np.asarray(p, dtype=float), 0, 1)
    safe_p = np.where(p > 0, p, 1)
    q = 1 - p
    safe_q = np.where(q > 0, q, 1)
    return -p * np.log2(safe_p) - q * np.log2(safe_q)


class GainRatioTree:
    """Binary C4.5-style tree for complete, continuous features."""

    def __init__(self, max_depth=6, min_leaf=8):
        self.max_depth = max_depth
        self.min_leaf = min_leaf

    def fit(self, x, y):
        self.root = self._grow(x, y, 0)
        return self

    def _split(self, x, y):
        n = len(y)
        parent_entropy = entropy(y.mean())
        candidates = []
        for j in range(x.shape[1]):
            order = np.argsort(x[:, j], kind="stable")
            values = x[order, j]
            cuts = np.flatnonzero(values[:-1] < values[1:]) + 1
            cuts = cuts[(cuts >= self.min_leaf) & (n - cuts >= self.min_leaf)]
            if len(cuts) == 0:
                continue
            left_pos = np.cumsum(y[order])[cuts - 1]
            right_pos = y.sum() - left_pos
            p_left = cuts / n
            gains = (parent_entropy - p_left * entropy(left_pos / cuts)
                     - (1 - p_left) * entropy(right_pos / (n - cuts)))
            best = int(np.argmax(gains))
            cut = cuts[best]
            gain = gains[best]
            threshold = (values[cut - 1] + values[cut]) / 2
            candidates.append((gain, gain / entropy(p_left[best]), j, threshold))
        if not candidates:
            return None
        mean_gain = np.mean([item[0] for item in candidates])
        eligible = [item for item in candidates
                    if item[0] >= mean_gain and item[0] > 1e-12]
        return max(eligible, key=lambda item: item[1]) if eligible else None

    def _grow(self, x, y, depth):
        majority = int(y.mean() >= 0.5)
        if depth == self.max_depth or len(y) < 2 * self.min_leaf or np.all(y == y[0]):
            return majority
        split = self._split(x, y)
        if split is None:
            return majority
        _, _, feature, threshold = split
        left = x[:, feature] <= threshold
        return (feature, threshold, self._grow(x[left], y[left], depth + 1),
                self._grow(x[~left], y[~left], depth + 1))

    def predict(self, x):
        def classify(row):
            node = self.root
            while isinstance(node, tuple):
                feature, threshold, left, right = node
                node = left if row[feature] <= threshold else right
            return node

        return np.array([classify(row) for row in x], dtype=int)


def save_figure(fig, name):
    fig.savefig(ASSETS / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_activations():
    x = np.linspace(-6, 6, 501)
    sigmoid = 1 / (1 + np.exp(-x))
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.35), layout="constrained")
    for ax, y, title in zip(axes, [sigmoid, np.maximum(x, 0)], ["Sigmoid", "ReLU"]):
        ax.plot(x, y, color="#244d80", linewidth=2)
        ax.axhline(0, color="0.4", linewidth=0.6, zorder=0)
        ax.axvline(0, color="0.4", linewidth=0.6, zorder=0)
        ax.set(xlabel="$x$", ylabel="$f(x)$", title=title)
        ax.grid(alpha=0.2)
    axes[0].axhline(1, color="0.5", linestyle="--", linewidth=0.7)
    axes[0].scatter([0], [0.5], color="#244d80", s=16)
    axes[1].scatter([0], [0], color="#244d80", s=16)
    save_figure(fig, "activations")


def iris_experiment():
    x, labels = load_iris(return_X_y=True)
    x_tr, x_te, y_tr, y_te = train_test_split(
        x, labels, test_size=0.2, stratify=labels, random_state=SEED
    )
    scaler = StandardScaler().fit(x_tr)
    x_tr, x_te = scaler.transform(x_tr), scaler.transform(x_te)
    y_tr, y_te = np.eye(3)[y_tr], np.eye(3)[y_te]
    histories, rows = {}, []
    settings = [(4, 0.1), (8, 0.1), (16, 0.1), (8, 0.01), (8, 1.0)]
    for width, rate in settings:
        model = IrisNetwork(width, SEED)
        history = model.fit(x_tr, y_tr, rate)
        histories[width, rate] = history
        _, test_accuracy = model.loss_and_accuracy(x_te, y_te)
        hits = np.flatnonzero(history[:, 1] >= 0.95)
        rows.append(dict(width=width, rate=rate, train_loss=history[-1, 0],
                         train_acc=history[-1, 1], test_acc=test_accuracy,
                         epoch95=int(hits[0] + 1) if len(hits) else None,
                         final50_loss_sd=float(np.std(history[-50:, 0]))))

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.35), layout="constrained")
    groups = ([(width, 0.1, f"$h={width}$") for width in (4, 8, 16)],
              [(8, rate, f"$\\eta={rate:g}$") for rate in (0.01, 0.1, 1)])
    for row, group in enumerate(groups):
        for width, rate, label in group:
            history = histories[width, rate]
            for col in range(2):
                axes[row, col].plot(np.arange(1, len(history) + 1), history[:, col],
                                    label=label, linewidth=1.3)
        for col, ylabel in enumerate(("Train loss", "Train accuracy")):
            ax = axes[row, col]
            ax.set(xlabel="Epoch", ylabel=ylabel)
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
    save_figure(fig, "iris_curves")
    return rows


def boundary(ax, model, grid, xx, yy, x_te, y_te):
    regions = model.predict(grid).reshape(xx.shape)
    ax.contourf(xx, yy, regions, levels=[-0.5, 0.5, 1.5],
                colors=["#dae8f8", "#fae0cc"])
    ax.contour(xx, yy, regions, levels=[0.5], colors="#494949", linewidths=0.7)
    for label, color, marker in [(0, "#2d64a0", "o"), (1, "#bc5824", "^")]:
        points = x_te[y_te == label]
        ax.scatter(points[:, 0], points[:, 1], color=color, marker=marker,
                   s=10, linewidths=0, alpha=0.85)
    ax.set(xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()))
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7)


def flip_labels(y, seed, fraction=0.2):
    noisy = y.copy()
    indices = np.random.default_rng(seed).choice(
        len(y), size=round(fraction * len(y)), replace=False
    )
    noisy[indices] = 1 - noisy[indices]
    return noisy


def binary_metrics(y, predicted):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predicted, average="binary", pos_label=1, zero_division=0
    )
    return dict(acc=float(accuracy_score(y, predicted)), precision=float(precision),
                recall=float(recall), f1=float(f1))


def moons_experiment():
    x, y = make_moons(n_samples=600, noise=0.24, random_state=SEED)
    x_tr, x_te, y_tr, y_te = train_test_split(
        x, y, test_size=0.25, stratify=y, random_state=SEED
    )
    y_tr_noisy, y_te_noisy = flip_labels(y_tr, 314), flip_labels(y_te, 271)
    xx, yy = np.meshgrid(np.linspace(x[:, 0].min() - 0.2, x[:, 0].max() + 0.2, 205),
                         np.linspace(x[:, 1].min() - 0.2, x[:, 1].max() + 0.2, 160))
    grid = np.c_[xx.ravel(), yy.ravel()]

    def svm(c, gamma=2, kernel="rbf"):
        return make_pipeline(StandardScaler(), SVC(kernel=kernel, C=c, gamma=gamma))

    fig, axes = plt.subplots(3, 3, figsize=(7.45, 5.15), layout="constrained",
                             sharex=True, sharey=True)
    sweep = []
    for row, c in enumerate((0.1, 3, 100)):
        for col, gamma in enumerate((0.1, 2, 50)):
            model = svm(c, gamma).fit(x_tr, y_tr)
            train, test = model.score(x_tr, y_tr), model.score(x_te, y_te)
            sweep.append(dict(C=c, gamma=gamma, train=train, test=test))
            ax = axes[row, col]
            boundary(ax, model, grid, xx, yy, x_te, y_te)
            ax.set_title(f"C={c:g}, gamma={gamma:g} | {test:.1%}", fontsize=8)
    fig.supxlabel("$x_1$", fontsize=9)
    fig.supylabel("$x_2$", fontsize=9)
    save_figure(fig, "svm_sweep")

    fig, axes = plt.subplots(2, 4, figsize=(8.1, 3.5), layout="constrained",
                             sharex=True, sharey=True)
    rows = []
    for row, (condition, train_labels) in enumerate(
        [("clean", y_tr), ("noisy", y_tr_noisy)]
    ):
        models = [
            ("RBF SVM", svm(3)),
            ("Linear SVM", svm(3, kernel="linear")),
            ("BP MLP", make_pipeline(StandardScaler(), MLPClassifier(
                hidden_layer_sizes=(10, 10), activation="relu", solver="adam",
                alpha=0.01, batch_size=32, learning_rate_init=0.01,
                max_iter=1500, tol=1e-5, n_iter_no_change=100, random_state=SEED
            ))),
            ("C4.5", GainRatioTree(max_depth=6, min_leaf=8)),
        ]
        for col, (name, model) in enumerate(models):
            model.fit(x_tr, train_labels)
            predicted = model.predict(x_te)
            clean_test = binary_metrics(y_te, predicted)
            rows.append(dict(condition=condition, model=name, test=clean_test,
                             train=float(accuracy_score(train_labels, model.predict(x_tr))),
                             noisy_test=binary_metrics(y_te_noisy, predicted)))
            ax = axes[row, col]
            boundary(ax, model, grid, xx, yy, x_te, y_te)
            ax.set_title(f"{name} | {clean_test['acc']:.1%}", fontsize=8)
        axes[row, 0].set_ylabel("Clean train" if row == 0 else "Noisy train", fontsize=8)
    fig.supxlabel("$x_1$", fontsize=9)
    fig.supylabel("$x_2$", fontsize=9)
    save_figure(fig, "moons_models")
    flexible_svm = svm(100, 50).fit(x_tr, y_tr_noisy)
    flexible_noisy = dict(train=float(flexible_svm.score(x_tr, y_tr_noisy)),
                          test=float(flexible_svm.score(x_te, y_te)))
    return sweep, rows, flexible_noisy


def main():
    ASSETS.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    plot_activations()
    iris = iris_experiment()
    sweep, moons, flexible_noisy = moons_experiment()
    results = dict(iris=iris, sweep=sweep, moons=moons, flexible_noisy=flexible_noisy,
                   versions=dict(numpy=np.__version__, sklearn=sklearn.__version__,
                                 matplotlib=matplotlib.__version__))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
