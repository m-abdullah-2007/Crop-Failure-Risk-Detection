# ==========================================================
# test_tree.py
# Owner   : Member 3
# Purpose : Check that decision_tree.py works.
#           Test 1 = impurity maths, Test 2 = easy fake data,
#           Test 3 = the real crop data.
# Run it from the project root folder:  python test_tree.py
# ==========================================================

import numpy as np
from decision_tree import DecisionTree, impurity

print('--- Test 1: impurity by hand ---')
print('gini    (75 normal, 25 risk):', round(impurity(75, 25, 'gini'), 4), '(expected 0.375)')
print('gini    (50 normal, 50 risk):', round(impurity(50, 50, 'gini'), 4), '(expected 0.5)')
print('gini    (all normal)        :', round(impurity(100, 0, 'gini'), 4), '(expected 0.0)')
print('entropy (50 normal, 50 risk):', round(impurity(50, 50, 'entropy'), 4), '(expected 1.0)')
print('entropy (all at risk)       :', round(impurity(0, 100, 'entropy'), 4), '(expected 0.0)')

# assert = "stop the program with an error if this is false"
assert abs(impurity(75, 25, 'gini') - 0.375) < 1e-9
assert abs(impurity(50, 50, 'entropy') - 1.0) < 1e-9
print('Test 1 passed')