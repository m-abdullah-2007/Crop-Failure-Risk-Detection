import numpy as np


class KNN:
    def __init__(self, metric='euclidean'):
        self.metric = metric

    def fit(self, X, y):
        self.X = X.astype(np.float32)
        self.y = np.asarray(y)
        self.sq = (self.X ** 2).sum(1)
        return self