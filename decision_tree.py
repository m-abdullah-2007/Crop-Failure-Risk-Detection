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
    
    
    
    
    

      #its job is to find the best cutting point for one features
    def _best_split_for_feature(self, values, y, parent_imp):

        n = len(y)
        
        unique_vals, inverse = np.unique(values, return_inverse=True)

        if len(unique_vals) < 2:
            return None, 0.0

        #count rows and atrisk rows for each value
        rows_per_val = np.bincount(inverse).tolist()   
        pos_per_val = np.bincount(inverse, weights=y).tolist()
        unique_vals = unique_vals.tolist()

        total_pos = sum(pos_per_val)

        best_t = None
        best_gain = 0.0

        left_n = 0
        left_pos = 0

        #move the cut from left to right
        for i in range(len(unique_vals) - 1):

            left_n += rows_per_val[i]
            left_pos += pos_per_val[i]

            right_n = n - left_n
            right_pos = total_pos - left_pos

            
            if left_n < self.min_leaf or right_n < self.min_leaf:
                continue

            
            imp_left = impurity(left_n - left_pos, left_pos, self.criterion)
            imp_right = impurity(right_n - right_pos, right_pos, self.criterion)

            # calculates the average impurity after splitting
            child_imp = (left_n * imp_left + right_n * imp_right) / n

            
            gain = parent_imp - child_imp

            if gain > best_gain:
                
                best_gain = gain
                
                best_t = (unique_vals[i] + unique_vals[i + 1]) / 2

        return best_t, best_gain
    
    
        
    #find the best split by checking all feature columns
    def _best_split(self, X, y):

        n1 = int(y.sum())  # count label 1 means at risk

        #impurity before splitting 
        parent_imp = impurity(len(y) - n1, n1, self.criterion)

        best_f = None
        best_t = None
        best_gain = 1e-9 

        #loops through every feature column
        for j in range(X.shape[1]):

            
            t, gain = self._best_split_for_feature(X[:, j], y, parent_imp)

            if t is not None and gain > best_gain:
                best_f = j
                best_t = t
                best_gain = gain

        return best_f, best_t    
    
    
     
    #build the tree by creating nodes and splitting the data
    def _build(self, X, y, depth):

        node = Node()
        node.prob = float(y.mean())

        #base case to stop the splitting 
        too_deep = depth >= self.max_depth
        too_small = len(y) < self.min_samples_split
        already_pure = node.prob == 0.0 or node.prob == 1.0

        if too_deep or too_small or already_pure:
            return node

        
        f, t = self._best_split(X, y)

        if f is None:
            return node

        #we are divide rows into left and right groups
        mask = X[:, f] <= t

        node.is_leaf = False
        node.feature = f
        node.threshold = t

        node.left = self._build(X[mask], y[mask], depth + 1)
        node.right = self._build(X[~mask], y[~mask], depth + 1)

        return node
    
    
     
    #make a prediction for one row by following the tree
    def _predict_one(self, row):

        node = self.root

        while not node.is_leaf:

            if row[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right

        return node.prob

    #get a risk score for every row
    def predict_proba(self, X):

        scores = []

        for row in X:
            score = self._predict_one(row)
            scores.append(score)

        return np.array(scores)

    #predict 1 for (at risk) or 0 for (normal)
    def predict(self, X):

        return (self.predict_proba(X) >= 0.5).astype(int)
    
    
    
      

    
    def print_tree(self, feature_names, max_show_depth=3):

        self._print_node(self.root, feature_names, 0, max_show_depth)

    def _print_node(self, node, names, depth, max_show_depth):

        pad = '       ' * depth

        if node.is_leaf:
            print(pad + 'LEAF: risk share =', round(node.prob, 3))
            return

        if depth >= max_show_depth:
            print(pad + '... (deeper levels hidden)')
            return

        print(pad + 'if', names[node.feature], '<=', round(node.threshold, 3), ':')

        self._print_node(node.left, names, depth + 1, max_show_depth)

        print(pad + 'else:')

        self._print_node(node.right, names, depth + 1, max_show_depth)
        
        
        