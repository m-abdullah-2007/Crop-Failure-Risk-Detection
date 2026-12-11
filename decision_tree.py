import math         # need math.log2 for the entrophy formula
import numpy as np     # need to hold and slice data arrays


# impurity->checks how mixed the data is
#where the n0 is no.of  normal crops season(label0)
#where the n1 is no. of crop season at risk(label1)
#criterion is method to measure mixing
def impurity(n0, n1, criterion):
    
    total = n0 + n1

    if total == 0:
        return 0.0

    p = n1 / total

    if criterion == 'gini':
        return 2 * p * (1 - p)


    if p == 0 or p == 1:
        return 0.0

    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))



#every node is like one box in our decision tree
class Node:
    def __init__(self):
        self.is_leaf = True       
        self.prob = 0.0            
        self.feature = None        
        self.threshold = None     
        self.left = None          
        self.right = None         