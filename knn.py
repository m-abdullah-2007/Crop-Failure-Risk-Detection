import numpy as np


class KNN:

    def __init__(self, metric='euclidean'):
        self.metric = metric

    def fit(self, X, y):
        self.X = X.astype(np.float32)
        self.y = np.asarray(y)

        self.sq = (self.X ** 2).sum(axis=1)

        return self

    def neighbors(self, Xq, kmax=15):
        Xq = Xq.astype(np.float32)

        out = np.empty((len(Xq), kmax), dtype=self.y.dtype)

        if self.metric == 'euclidean':
            chunk = 500
        else:
            chunk = 8

        for s in range(0, len(Xq), chunk):
            q = Xq[s:s + chunk]

            if self.metric == 'euclidean':
                D = (q ** 2).sum(1)[:, None] + self.sq[None, :] - 2 * q @ self.X.T
            else:
                D = np.abs(q[:, None, :] - self.X[None, :, :]).sum(2)

            idx = np.argpartition(D, kmax - 1, axis=1)[:, :kmax]

            rows = np.arange(len(q))[:, None]
            order = np.argsort(D[rows, idx], axis=1)

            out[s:s + len(q)] = self.y[idx[rows, order]]

        return out

    def predict_from(self, nb, k):
        return (nb[:, :k].mean(axis=1) >= 0.5).astype(int)

    def predict(self, Xq, k=5):
        return self.predict_from(self.neighbors(Xq, k), k)