import numpy as np
from decision_tree import DecisionTree, impurity

print(' Test 1:-> impurity by hand')
print('gini    (75 normal, 25 risk):', round(impurity(75, 25, 'gini'), 4), '(expected 0.375)')
print('gini    (50 normal, 50 risk):', round(impurity(50, 50, 'gini'), 4), '(expected 0.5)')
print('gini    (all normal)        :', round(impurity(100, 0, 'gini'), 4), '(expected 0.0)')
print('entropy (50 normal, 50 risk):', round(impurity(50, 50, 'entropy'), 4), '(expected 1.0)')
print('entropy (all at risk)       :', round(impurity(0, 100, 'entropy'), 4), '(expected 0.0)')

# assert => stop the program with an error if this is false
assert abs(impurity(75, 25, 'gini') - 0.375) < 1e-9
assert abs(impurity(50, 50, 'entropy') - 1.0) < 1e-9
print('Test 1 passed')






print('Test 2:-> fake data')
rng = np.random.default_rng(0) # fixed seed so results repeat
X = rng.normal(size=(800, 6))  # 800 rows, 6 random features
y = ((X[:, 0] > 0.2) & (X[:, 1] < 0.5)).astype(int)

Xtr, ytr = X[:600], y[:600]    # first 600 rows = training
Xte, yte = X[600:], y[600:]      # last 200 rows = testing

for crit in ['gini', 'entropy']:
    for depth in [1, 2, 3, 6]:
        model = DecisionTree(crit, depth).fit(Xtr, ytr)
        acc = (model.predict(Xte) == yte).mean()   # share of correct predictions
        print(crit, 'depth', depth, 'test accuracy', round(acc, 3))
print('Test 2 finished (depth 1 should be lower, depth 2+ should be near 1.0)')


