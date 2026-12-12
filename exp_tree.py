import os  # to create the results folder
import time   # to measure how long training/prediction take
import pandas as pd   # to save the results table as a CSV file
from prep import get_data # data function
from decision_tree import DecisionTree

#check whether metrics.py exists.
if os.path.exists('metrics.py'):

    from metrics import report

else:

    #calculate the metrics ourselves
    def report(y_true, y_pred):

        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())

        accuracy = (tp + tn) / len(y_true)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0

        return dict(
            accuracy=round(accuracy, 4),
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1=round(f1, 4),
            tn=tn,
            fp=fp,
            fn=fn,
            tp=tp
        )
        


#create the results folder if it does not exist
os.makedirs('results', exist_ok=True)

#load the crop data
d = get_data()

#store the results of all trees
rows = []

#try both Gini and Entropy
for crit in ['gini', 'entropy']:

    #try eight different tree depths
    for depth in [2, 3, 4, 6, 8, 10, 12, 16]:

        #train the tree and measure the time
        start = time.time()

        model = DecisionTree(crit, depth).fit(d['Xtr'], d['ytr'])

        fit_seconds = time.time() - start

        #predict the test data and measure the time
        start = time.time()

        test_pred = model.predict(d['Xte'])

        predict_seconds = time.time() - start

        #calculate the test scores
        row = report(d['yte'], test_pred)

        row['criterion'] = crit
        row['max_depth'] = depth

        #calculate training accuracy
        train_predictions = model.predict(d['Xtr'])
        train_scores = report(d['ytr'], train_predictions)

        row['train_acc'] = train_scores['accuracy']

        row['fit_sec'] = round(fit_seconds, 2)
        row['predict_sec'] = round(predict_seconds, 3)

        #add this tree's results to our list
        rows.append(row)

        print(crit, 'depth', depth, '-> test F1 =', row['f1'])        
        
        


#save all results
pd.DataFrame(rows).to_csv('results/tree_results.csv', index=False)

print('Saved results/tree_results.csv (16 rows)')