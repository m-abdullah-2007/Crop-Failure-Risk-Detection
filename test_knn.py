import numpy as np
from knn import KNN

rng = np.random.default_rng(0)

X = rng.normal(size=(600, 5))
y = (X[:, 0] + X[:, 1] > 0).astype(int)

Xtr = X[:500]
ytr = y[:500]
Xte = X[500:]
yte = y[500:]


def naive(q, k, metric):
    if metric == 'euclidean':
        d = np.sqrt(((Xtr - q) ** 2).sum(axis=1))
    else:
        d = np.abs(Xtr - q).sum(axis=1)

    indexes = np.argsort(d)[:k]
    return int(ytr[indexes].mean() >= 0.5)


for metric in ['euclidean', 'manhattan']:

    m = KNN(metric).fit(Xtr, ytr)
    nb = m.neighbors(Xte, 15)

    assert nb.shape == (100, 15)

    for k in [1, 3, 5, 15]:
        predictions = m.predict_from(nb, k)
        accuracy = (predictions == yte).mean()

        print(metric, 'k =', k, 'accuracy =', round(accuracy, 3))

    fast = m.predict_from(nb, 5)[:20]

    slow = np.array([naive(Xte[i], 5, metric) for i in range(20)])

    assert (fast == slow).all(), 'fast KNN disagrees with brute force'

    print(metric, 'matches brute force')

print('KNN dummy test finished')