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
        
        
        

#DecisionTree class builds and trains our decision tree

class DecisionTree:

    def __init__(self, criterion='gini', max_depth=8,min_samples_split=10, min_leaf=5): 
         
        self.criterion = criterion
        self.max_depth = max_depth        #max no. of questions in a row
        self.min_samples_split = min_samples_split   #min rows needed to split a node
        self.min_leaf = min_leaf    # min row allowed in each final box 
        self.root = None  

    #fit()means learning from the training data
    #where X contains input features and y contains answers (0 or 1)
    def fit(self, X, y):

        X = np.asarray(X)           #convrt features into a numpy array
        y = np.asarray(y).astype(int)  #convert labels into whole numbers

        self.root = self._build(X, y, 0)  #start building from depth 0

        return self  #return the trained tree