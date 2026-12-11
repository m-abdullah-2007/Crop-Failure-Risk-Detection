import os
import time
import pandas as pd

from prep import get_data
from knn import KNN
from metrics import report


N_TEST = 2000

os.makedirs('results', exist_ok=True)

data = get_data()

Xte = data['Xte'][:N_TEST]
yte = data['yte'][:N_TEST]

rows = []

for metric in ['euclidean', 'manhattan']:

    model = KNN(metric).fit(data['Xtr'], data['ytr'])

    start = time.time()
    neighbors = model.neighbors(Xte, 15)
    search_time = round(time.time() - start, 1)

    for k in [1, 3, 5, 7, 11, 15]:

        predictions = model.predict_from(neighbors, k)
        results = report(yte, predictions)

        results['metric'] = metric
        results['k'] = k
        results['neighbour_search_sec'] = search_time

        rows.append(results)

        print(metric, k, results['f1'])

res = pd.DataFrame(rows)

res.to_csv('results/knn_results.csv', index=False)

best = res.sort_values('f1', ascending=False).iloc[0]

print('BEST:', best['metric'], 'k =', best['k'],
      'F1 =', best['f1'], 'recall =', best['recall'])