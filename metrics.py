import numpy as np

## tn = 
def confusion(y, p): ## y is true values, and p = predicted values
    y, p = np.asarray(y), np.asarray(p)
    return (int(((y == 0) & (p == 0)).sum()), int(((y == 0) & (p == 1)).sum()),
            int(((y == 1) & (p == 0)).sum()), int(((y == 1) & (p == 1)).sum()))  # tn, fp, fn, tp
    ## tn = actually 0, predicted 0; result is normal; predictino was correct, fp = Actually 0, predicted false; false alarm
    ## fn = actually 1, predicted 0 ; missed a failure , tp = Actually 1 , predicted 1; correctly warned

def report(y, p):
    tn, fp, fn, tp = confusion(y, p)
    acc = (tn + tp) / len(y) ## this is sum of all the predictions that were right
    prec = tp / (tp + fp) if tp + fp else 0.0 ## this gives fraction of actual faults from warned failures by the model
    rec = tp / (tp + fn) if tp + fn else 0.0 ## this give fraction of only caught failures from actual failures
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0 ## 2PR / (P + R) is just the harmonic mean of precision and rec, it punishes imbalance between prec and rec
    return dict(accuracy=round(acc, 4), precision=round(prec, 4), recall=round(rec, 4),
                f1=round(f1, 4), tn=tn, fp=fp, fn=fn, tp=tp)

class MajorityBaseline:
    def fit(self, X, y):
        self.c = int(np.mean(y) >= 0.5)
        return self

    def predict(self, X):
        return np.full(len(X), self.c)

## a model can't score well by being good at precision but terrible at recall, or the other way around. It has to balance both.
##High recall: nearly every real failure gets caught. But the model may also warn about lots of healthy seasons (false alarms), so precision can be low.
##High precision: when the model warns, it's almost always right. But it may stay quiet on many real failures (missed failures), so recall can be low.