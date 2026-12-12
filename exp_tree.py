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
        
        