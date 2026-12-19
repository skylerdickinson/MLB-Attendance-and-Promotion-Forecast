import numpy as np

import config


def solve(x, y, alpha):
    mean = x.mean(axis=0)
    centre = y.mean()
    xc = x - mean
    beta = np.linalg.solve(xc.T @ xc + alpha * np.eye(x.shape[1]), xc.T @ (y - centre))
    return beta, mean, centre


class Ridge:
    def __init__(self, num, cat):
        self.num = list(num)
        self.cat = list(cat)

    def design(self, frame):
        parts = []
        if self.num:
            x = frame[self.num].to_numpy(float)
            x = np.where(np.isnan(x), self.fill, x)
            parts.append((x - self.centre) / self.scale)
        for name in self.cat:
            values = frame[name].to_numpy()[:, None]
            parts.append((values == np.array(self.levels[name])[None, :]).astype(float))
        return np.hstack(parts)

    def fit(self, frame, y, groups):
        if self.num:
            x = frame[self.num].to_numpy(float)
            self.fill = np.where(np.isnan(x).all(axis=0), 0.0, np.nanmedian(np.where(np.isnan(x).all(axis=0), 0.0, x), axis=0))
            x = np.where(np.isnan(x), self.fill, x)
            self.centre = x.mean(axis=0)
            self.scale = np.where(x.std(axis=0) == 0, 1.0, x.std(axis=0))
        self.levels = {name: sorted(frame[name].unique()) for name in self.cat}
        design = self.design(frame)
        folds = sorted(set(groups))
        best = config.RIDGE_ALPHAS[len(config.RIDGE_ALPHAS) // 2]
        if len(folds) >= 2:
            scores = []
            for alpha in config.RIDGE_ALPHAS:
                errors = []
                for fold in folds:
                    held = groups == fold
                    beta, mean, centre = solve(design[~held], y[~held], alpha)
                    errors.append(np.abs(y[held] - (centre + (design[held] - mean) @ beta)))
                scores.append(np.concatenate(errors).mean())
            best = config.RIDGE_ALPHAS[int(np.argmin(scores))]
        self.alpha = best
        self.beta, self.mean, self.intercept = solve(design, y, best)
        return self

    def predict(self, frame):
        return self.intercept + (self.design(frame) - self.mean) @ self.beta


class Boost:
    def __init__(self, columns):
        self.columns = list(columns)

    def matrix(self, frame):
        x = frame[self.columns].to_numpy(float)
        return np.where(np.isnan(x), self.fill, x)

    def codes(self, x):
        out = np.empty(x.shape, dtype=np.int64)
        for j, edges in enumerate(self.edges):
            out[:, j] = np.searchsorted(edges, x[:, j], side="right")
        return out

    def fit(self, frame, y):
        raw = frame[self.columns].to_numpy(float)
        empty = np.isnan(raw).all(axis=0)
        self.fill = np.where(empty, 0.0, np.nanmedian(np.where(empty, 0.0, raw), axis=0))
        x = np.where(np.isnan(raw), self.fill, raw)
        levels = np.linspace(0, 1, config.BINS + 1)[1:-1]
        self.edges = [np.unique(np.quantile(x[:, j], levels)) for j in range(x.shape[1])]
        bins = self.codes(x)
        self.start = y.mean()
        self.trees = []
        pred = np.full(len(y), self.start)
        for _ in range(config.TREES):
            tree = self.grow(bins, y - pred, np.arange(len(y)), 0)
            step = np.zeros(len(y))
            self.walk(tree, x, np.arange(len(y)), step)
            pred += config.RATE * step
            self.trees.append(tree)
        return self

    def grow(self, bins, g, idx, depth):
        n = len(idx)
        total = g[idx].sum()
        value = total / (n + config.LAMBDA)
        if depth == config.DEPTH or n < 2 * config.MIN_LEAF:
            return value
        features = bins.shape[1]
        flat = (bins[idx] + np.arange(features) * config.BINS).ravel()
        size = features * config.BINS
        count = np.bincount(flat, minlength=size).reshape(features, config.BINS).astype(float)
        sums = np.bincount(flat, weights=np.repeat(g[idx], features), minlength=size).reshape(features, config.BINS)
        cl = np.cumsum(count, axis=1)[:, :-1]
        sl = np.cumsum(sums, axis=1)[:, :-1]
        cr = n - cl
        sr = total - sl
        valid = (cl >= config.MIN_LEAF) & (cr >= config.MIN_LEAF)
        if not valid.any():
            return value
        gain = sl ** 2 / (cl + config.LAMBDA) + sr ** 2 / (cr + config.LAMBDA) - total ** 2 / (n + config.LAMBDA)
        gain = np.where(valid, gain, -np.inf)
        j, k = np.unravel_index(int(np.argmax(gain)), gain.shape)
        if gain[j, k] <= 1e-9 or k >= len(self.edges[j]):
            return value
        left = bins[idx, j] <= k
        return (j, self.edges[j][k], self.grow(bins, g, idx[left], depth + 1), self.grow(bins, g, idx[~left], depth + 1))

    def walk(self, node, x, idx, out):
        if not isinstance(node, tuple):
            out[idx] = node
            return
        j, threshold, left, right = node
        mask = x[idx, j] < threshold
        self.walk(left, x, idx[mask], out)
        self.walk(right, x, idx[~mask], out)

    def predict(self, frame):
        x = self.matrix(frame)
        pred = np.full(len(x), self.start)
        step = np.zeros(len(x))
        for tree in self.trees:
            self.walk(tree, x, np.arange(len(x)), step)
            pred += config.RATE * step
        return pred
