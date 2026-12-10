# CS220 Project Manual: Crop Failure Risk Prediction

**Course:** CS220 Artificial Intelligence, Fall 2026
**Team:** 4 members, 4 phases (one phase per member)
**Techniques:** KNN, Decision Tree (both mandatory), K-Means (optional), all written from scratch with NumPy
**Time available:** 3 days

Follow this manual top to bottom. Part 0 is done by everyone together. Parts 1 to 4 are one phase per member and run in parallel. Part 5 is the final integration day, done by everyone.

---

## How to use this manual

1. Decide today who is Member 1, 2, 3 and 4 (table below). Write the names on the first page of your report.
2. Do **Part 0 together** (about 1.5 hours). Nobody starts their phase until Part 0 is done.
3. Each member then follows only their own phase, in order, step by step. Every phase ends with a **Definition of Done** checklist. Do not skip it.
4. Two hand-offs block other people, so do them first:
   - Member 1 must push `prep.py` by **Day 1 midday**.
   - Member 4 must push `metrics.py` by **Day 1 midday**.
5. Members 2 and 3 can start before the data is ready by using the dummy-data test in their phase.

### Important rule about AI tools

The course guidelines say AI tools may help you learn, debug and write better, but **must not write the core algorithm for you**, every use must be **disclosed in the report**, and you must be able to **explain and defend every line** in the viva.

This manual contains reference code. Treat it as a reference, not as something to copy-paste and forget:

- Read each function, understand it, then **type it yourself** and change names, comments and structure into your own style.
- Run it, break it on purpose, and fix it.
- Write exactly what you used AI for in the disclosure table (Part 5).
- Work you cannot explain is treated as not yours, and marks can differ between members.

### Phase map

| Phase | Member | Main job | Files you own | Needed by others |
|---|---|---|---|---|
| 1 | Member 1 | Data, label, features, split, EDA, ablation experiments, demo | `prep.py`, `eda.py`, `exp_extra.py`, `demo.py` | `prep.py` is needed by everyone |
| 2 | Member 2 | KNN from scratch and its experiments | `knn.py`, `test_knn.py`, `exp_knn.py` | none |
| 3 | Member 3 | Decision Tree from scratch and its experiments | `decision_tree.py`, `test_tree.py`, `exp_tree.py` | none |
| 4 | Member 4 | Repo owner, metrics, baseline, K-Means, plots, sklearn check, README | `metrics.py`, `kmeans.py`, `exp_kmeans.py`, `make_plots.py`, `sanity_sklearn.py`, `README.md` | `metrics.py` is needed by everyone |

### Day-by-day overview

| When | Member 1 | Member 2 | Member 3 | Member 4 |
|---|---|---|---|---|
| Day 1 morning | Part 0 together | Part 0 together | Part 0 together | Part 0 together, creates repo |
| Day 1 midday | Push `prep.py` | Start KNN, dummy test | Start tree, dummy test | Push `metrics.py` |
| Day 1 afternoon | EDA, push | Finish KNN, push | Finish tree, push | README skeleton, K-Means start |
| Day 1 evening | Check everyone's code runs on real data | same | same | same |
| Day 2 morning | `exp_extra.py` | `exp_knn.py` | `exp_tree.py` | `sanity_sklearn.py` |
| Day 2 afternoon | Analysis notes | Analysis notes | Analysis notes | `make_plots.py`, K-Means |
| Day 3 | Part 5 together: report, README, demo, rehearsal, final checks | | | |

---

# Part 0: Setup (everyone together, about 1.5 hours)

## 0.1 Understand the project in one page

**Problem.** Predict whether a crop season is at risk of failure (low yield) using weather and farming inputs.

**AI formulation (copy this into the report).**

- **Task:** supervised binary classification. Clustering (K-Means) is used as an extra unsupervised comparison.
- **Input features:** rainfall (mm per year), average temperature, pesticides (tonnes), crop type (`Item`), country (`Area`).
- **Label:** 1 = at risk of failure, 0 = normal.
- **Label rule:** the dataset only has the yield (hg/ha), not a failure label, so we define it. A row is **at risk** if its yield is at or below the **25th percentile of that crop's yields**. A per-crop rule is used because yields differ hugely between crops (potatoes yield many times more than yams), so one global cutoff would be meaningless.
- **Leakage rule:** yield is used only to create the label and is **never** used as a feature.
- **Course techniques:** K-Nearest Neighbours, Decision Tree (Gini and entropy), K-Means.
- **Success measure:** F1 and recall on the at-risk class, plus accuracy, precision and confusion matrix, compared against a majority-class baseline.

## 0.2 Install Python and tools (every member, on your own laptop)

1. Install **Python 3.10 or newer** from python.org. Check:
   ```
   python --version
   ```
   (On Mac or Linux you may need `python3`.)
2. Install **Git** from git-scm.com. Check:
   ```
   git --version
   ```
3. Make sure you have your own **GitHub account**.
4. Tell Git who you are. **Use the same email as your GitHub account**, otherwise your commits will not count as yours:
   ```
   git config --global user.name "Your Name"
   git config --global user.email "your-github-email@example.com"
   ```

## 0.3 Create the GitHub repository (Member 4 only)

1. On GitHub click **New repository**. Name it `cs220-crop-risk`. Choose **Private**. Tick "Add a README" is optional. Create it.
2. Go to **Settings, Collaborators, Add people**. Add the other three members by username. They must accept the email invitation.
3. Rules for the whole project:
   - The repo stays **private** until demo day. Never share it with other groups.
   - Make it **public** only on the day of the presentation.

## 0.4 Everyone clones the repo

```
git clone https://github.com/<owner-username>/cs220-crop-risk.git
cd cs220-crop-risk
```

Create a virtual environment and install packages:

```
python -m venv .venv
```

Activate it:

- Windows: `.venv\Scripts\activate`
- Mac or Linux: `source .venv/bin/activate`

Then:

```
pip install numpy pandas matplotlib scikit-learn
```

## 0.5 Create the folder structure (Member 4 does this once, then pushes)

Inside the repo create:

```
cs220-crop-risk/
  data/                 (dataset goes here)
  results/              (generated CSVs and plots go here)
  prep.py               Member 1
  eda.py                Member 1
  exp_extra.py          Member 1
  demo.py               Member 1
  knn.py                Member 2
  test_knn.py           Member 2
  exp_knn.py            Member 2
  decision_tree.py      Member 3
  test_tree.py          Member 3
  exp_tree.py           Member 3
  metrics.py            Member 4
  kmeans.py             Member 4
  exp_kmeans.py         Member 4
  make_plots.py         Member 4
  sanity_sklearn.py     Member 4
  requirements.txt
  README.md
  .gitignore
```

Create `requirements.txt`:

```
numpy
pandas
matplotlib
scikit-learn
```

Create `.gitignore`:

```
__pycache__/
.venv/
*.pyc
```

Push it:

```
git add .
git commit -m "Add requirements and gitignore"
git push
```

Everyone else runs `git pull`.

## 0.6 Get the dataset (Member 1 downloads, then pushes)

1. Go to Kaggle and search for the **Crop Yield Prediction Dataset** (FAO-based, file `yield_df.csv`, about 28,000 rows, columns for country, crop, year, yield, rainfall, pesticides, temperature). This is the dataset you got approved.
2. Download `yield_df.csv` and put it in the `data/` folder.
3. Open it once (Excel or a text editor) and check the column names. You should see something like: `Area`, `Item`, `Year`, `hg/ha_yield`, `average_rain_fall_mm_per_year`, `pesticides_tonnes`, `avg_temp`, and possibly an unnamed index column.
4. **If any column name differs** from the list above, change the names at the top of `prep.py` (Phase 1) before anything else.
5. Commit the dataset (it is small) and write the Kaggle link in the README later:
   ```
   git add data/yield_df.csv
   git commit -m "Add crop yield dataset"
   git push
   ```

## 0.7 Git habits (everyone, every day)

- Work **only in your own files**, so there are no merge conflicts.
- Commit **often** with meaningful messages. Each phase lists the commits you should make.
- Before every push:
  ```
  git pull --rebase
  git add <your files>
  git commit -m "message"
  git push
  ```
- If `git push` is rejected, run `git pull --rebase` and push again.
- Never run `git add .` blindly late at night: you may commit other people's half-done files or temp files.
- Check your commits at any time with `git log --oneline`.

**Part 0 Definition of Done**

- [ ] Repo exists, is private, all 4 members are collaborators
- [ ] All 4 members cloned it and the virtual environment works
- [ ] `data/yield_df.csv` is in the repo
- [ ] Everyone knows which phase is theirs

---

# Phase 1: Data, Label, Features, EDA, Extra Experiments, Demo (Member 1)

**You are the foundation: everyone is blocked until `prep.py` works. Do steps 1.1 to 1.4 first and push by Day 1 midday.**

## What you must be able to explain in the viva

Why duplicates are removed before splitting, how the label is made and why it is per crop, why scaling is fit on training rows only, what one-hot encoding is, and why yield is never a feature.

## Step 1.1: Write `prep.py` (Day 1 morning)

Create `prep.py`. Build it in this order and commit after each piece:

1. Imports, constants, `load_clean()`
2. `stratified_split()`
3. `get_data()`
4. The `__main__` self-check

Reference code:

```python
import numpy as np
import pandas as pd

RAW = 'data/yield_df.csv'
NEIGHBOURS = ['Pakistan', 'India', 'Afghanistan', 'Iran', 'China', 'Bangladesh', 'Nepal', 'Sri Lanka']
NUM = ['average_rain_fall_mm_per_year', 'avg_temp', 'pesticides_tonnes']  # order matters for demo.py


def load_clean():
    df = pd.read_csv(RAW)
    df = df.drop(columns=[c for c in df.columns if c.startswith('Unnamed')])
    df = df.rename(columns={'hg/ha_yield': 'yield'})
    df = df.dropna().drop_duplicates().reset_index(drop=True)   # remove duplicates BEFORE splitting
    q25 = df.groupby('Item')['yield'].transform(lambda s: s.quantile(0.25))
    df['label'] = (df['yield'] <= q25).astype(int)               # 1 = at risk of failure
    return df                                                    # yield is never used as a feature


def stratified_split(y, test_frac=0.2, seed=42):
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n = int(len(idx) * test_frac)
        te += list(idx[:n])
        tr += list(idx[n:])
    tr, te = np.array(tr), np.array(te)
    rng.shuffle(tr)
    rng.shuffle(te)
    return tr, te


def get_data(use_area=True, use_pesticides=True, scale=True, seed=42):
    df = load_clean()
    y = df['label'].values
    tr, te = stratified_split(y, 0.2, seed)
    num = NUM if use_pesticides else NUM[:2]
    Xn = df[num].values.astype(float)
    mu, sd = np.zeros(len(num)), np.ones(len(num))
    if scale:                                   # fit scaler on TRAIN rows only
        mu, sd = Xn[tr].mean(0), Xn[tr].std(0)
        Xn = (Xn - mu) / sd
    cat = pd.get_dummies(df[['Item'] + (['Area'] if use_area else [])])
    X = np.hstack([Xn, cat.values.astype(float)]).astype(np.float32)
    return dict(X=X, y=y, Xtr=X[tr], ytr=y[tr], Xte=X[te], yte=y[te],
                nb_te=df['Area'].iloc[te].isin(NEIGHBOURS).values,
                cols=num + list(cat.columns), mu=mu, sd=sd, df=df)


if __name__ == '__main__':
    d = get_data()
    df = d['df']
    print('rows after cleaning:', len(df), '| at-risk share:', round(df['label'].mean(), 3))
    print('neighbours found:', sorted(set(df['Area']) & set(NEIGHBOURS)))
    print('train/test shapes:', d['Xtr'].shape, d['Xte'].shape)
```

What each part does (learn this):

| Piece | Purpose |
|---|---|
| `dropna().drop_duplicates()` | The Kaggle file contains repeated rows. If a copy lands in the test set while the original is in training, accuracy looks better than it is. |
| `groupby('Item').transform(quantile 0.25)` | Gives each row the 25th percentile yield of its own crop. Rows at or below it are label 1. |
| `stratified_split` | Splits 80/20 **inside each class**, so train and test both keep about 25% at-risk. |
| scaling `(x - mu) / sd` | Puts rainfall, temperature and pesticides on the same scale. `mu` and `sd` come from training rows only, so the test set never influences training. |
| `get_dummies` | One-hot encoding: turns crop and country names into 0/1 columns. |
| `nb_te` | A True/False mask marking test rows from Pakistan and its neighbours, used later. |

## Step 1.2: Run it and write down the numbers

```
python prep.py
```

Expected output looks like: a row count a bit below 28,242 (duplicates removed), an at-risk share close to 0.25, a list of neighbour countries found, and train/test shapes with about 80% / 20% of the rows.

**Write these numbers in a notes file** (`notes_member1.txt`, do not commit if you do not want to). They go into the report:

- rows before and after cleaning
- number of duplicates removed
- at-risk share
- which neighbour countries exist in the data and how many rows each has
- number of feature columns

**If you get `KeyError`:** a column name differs. Print `pd.read_csv(RAW).columns` and fix `NUM` and the rename line.

## Step 1.3: Push `prep.py` (Day 1 midday, this unblocks everyone)

Suggested commit sequence (make these as separate commits as you write):

```
git commit -m "Add data loading and duplicate removal"
git commit -m "Add per-crop at-risk label"
git commit -m "Add stratified train/test split"
git commit -m "Add feature encoding and scaling in get_data"
git commit -m "Add prep self-check"
git push
```

Then message the group: "prep.py is pushed, run `git pull`".

## Step 1.4: Tell the others what `get_data()` returns

Post this in your group chat:

```
d = get_data()
d['Xtr'], d['ytr']   training features and labels
d['Xte'], d['yte']   test features and labels
d['nb_te']           True for test rows from Pakistan/neighbours
d['X'], d['y']       all rows (used for the demo)
d['cols']            feature column names
d['df']              the cleaned DataFrame
Options: get_data(use_area=False), get_data(use_pesticides=False), get_data(scale=False)
```

## Step 1.5: Write `eda.py` (Day 1 afternoon)

EDA = exploratory data analysis. It produces the plots and tables for the Data section of the report.

```python
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prep import load_clean, NUM, NEIGHBOURS

os.makedirs('results', exist_ok=True)
df = load_clean()

print(df.describe().round(2))
print('class share:')
print(df['label'].value_counts(normalize=True).round(3))
print('yield per crop:')
print(df.groupby('Item')['yield'].describe().round(0))
print('correlations:')
print(df[NUM + ['yield']].corr().round(3))
print('rows per neighbour country:')
print(df[df['Area'].isin(NEIGHBOURS)]['Area'].value_counts())

df['label'].value_counts().sort_index().plot.bar()
plt.title('Class balance (1 = at risk)')
plt.savefig('results/eda_class_balance.png', dpi=150)
plt.close('all')

for col, name in [('average_rain_fall_mm_per_year', 'rain'), ('avg_temp', 'temp'), ('pesticides_tonnes', 'pesticides')]:
    plt.scatter(df[col], df['yield'], s=3, alpha=0.3)
    plt.xlabel(col)
    plt.ylabel('yield (hg/ha)')
    plt.title(f'{name} vs yield')
    plt.savefig(f'results/eda_{name}_vs_yield.png', dpi=150)
    plt.close('all')

df.boxplot(column='yield', by='Item', rot=75, figsize=(9, 6))
plt.title('Yield by crop (why a per-crop label is needed)')
plt.suptitle('')
plt.tight_layout()
plt.savefig('results/eda_yield_by_crop.png', dpi=150)
plt.close('all')
print('plots saved in results/')
```

Run `python eda.py`. Look at the plots. Write 4 to 6 sentences in your notes about what you see (for example: yields differ hugely between crops, correlations with weather are weak, class balance is about 75/25).

Commit:

```
git add eda.py results/eda_*.png
git commit -m "Add EDA script and plots"
git push
```

## Step 1.6: Check that the others' code runs on real data (Day 1 evening)

When Members 2 and 3 have pushed `knn.py` and `decision_tree.py`, run their dummy tests after `git pull` and check that `prep.py` works with them. You are the data owner, so if their code crashes on real data because of your feature shapes, help fix it.

## Step 1.7: Write `exp_extra.py` (Day 2 morning)

This runs the baseline, the ablations (what happens if we remove scaling, pesticides or the country column), and the Pakistan experiments. It needs `knn.py`, `decision_tree.py` and `metrics.py` to be pushed first.

```python
import os
import numpy as np
import pandas as pd
from prep import get_data, NEIGHBOURS
from knn import KNN
from decision_tree import DecisionTree
from metrics import report, MajorityBaseline

N = 2000
os.makedirs('results', exist_ok=True)


def run(Xtr, ytr, Xte, yte):
    Xte, yte = Xte[:N], yte[:N]
    preds = {'baseline': MajorityBaseline().fit(Xtr, ytr).predict(Xte),
             'knn_k5': KNN().fit(Xtr, ytr).predict(Xte, 5),
             'tree_d8': DecisionTree('gini', 8).fit(Xtr, ytr).predict(Xte)}
    out = {}
    for name, p in preds.items():
        r = report(yte, p)
        out.update({f'{name}_{k}': r[k] for k in ('accuracy', 'recall', 'f1')})
    return out


rows = []
for name, kw in [('full features', {}), ('no scaling', {'scale': False}),
                 ('no pesticides', {'use_pesticides': False}), ('no country column', {'use_area': False})]:
    d = get_data(**kw)
    rows.append(dict(setting=name, **run(d['Xtr'], d['ytr'], d['Xte'], d['yte'])))
    print(name, 'done')

d = get_data()                                   # neighbours inside the normal test split
m = d['nb_te']
rows.append(dict(setting=f'Pakistan+neighbours (test rows, n={m.sum()})',
                 **run(d['Xtr'], d['ytr'], d['Xte'][m], d['yte'][m])))

d = get_data(use_area=False)                     # train on other countries, test on neighbours only
nb = d['df']['Area'].isin(NEIGHBOURS).values
rows.append(dict(setting=f'Unseen countries: train non-neighbours, test neighbours (n={nb.sum()})',
                 **run(d['X'][~nb], d['y'][~nb], d['X'][nb], d['y'][nb])))
pd.DataFrame(rows).to_csv('results/extra_results.csv', index=False)
print(pd.DataFrame(rows).to_string())
```

Run: `python exp_extra.py`

What the experiments mean:

| Setting | Question it answers |
|---|---|
| full features | Our normal result |
| no scaling | Does KNN need scaling? (it should get worse, the tree should barely change) |
| no pesticides | How useful is the pesticides feature? |
| no country column | Does the model only memorise countries? |
| Pakistan + neighbours | How well do we do on the region you care about? |
| Unseen countries | Can the model generalise to countries it never saw? (the honest, harder test) |

**Note:** the baseline predicts "normal" for everything. Its accuracy is about 75%, but its recall and F1 for at-risk are 0. That is why accuracy alone is misleading.

Commit:

```
git add exp_extra.py results/extra_results.csv
git commit -m "Add ablation and Pakistan experiments"
git push
```

## Step 1.8: Write `demo.py` (Day 2 afternoon)

The demo takes weather and farm inputs and prints a risk prediction. Needs the tree and KNN pushed.

```python
import argparse
import numpy as np
from prep import get_data
from knn import KNN
from decision_tree import DecisionTree

ap = argparse.ArgumentParser()
ap.add_argument('--country', default='Pakistan')
ap.add_argument('--crop', default='Wheat')
ap.add_argument('--rain', type=float, default=494)      # mm per year
ap.add_argument('--temp', type=float, default=25)       # average C
ap.add_argument('--pest', type=float, default=60000)    # tonnes
a = ap.parse_args()

d = get_data()
tree = DecisionTree('gini', 8).fit(d['X'], d['y'])
knn = KNN().fit(d['X'], d['y'])

x = np.zeros(len(d['cols']), dtype=np.float32)
x[:3] = (np.array([a.rain, a.temp, a.pest]) - d['mu']) / d['sd']
for name in (f'Item_{a.crop}', f'Area_{a.country}'):
    if name not in d['cols']:
        raise SystemExit(f'Unknown value: {name}')
    x[d['cols'].index(name)] = 1

p = tree.predict_proba(x[None, :])[0]
v = knn.predict(x[None, :], 5)[0]
print(f'{a.crop} in {a.country}: rain={a.rain}, temp={a.temp}, pesticides={a.pest}')
print(f'Decision Tree: {"AT RISK" if p >= 0.5 else "NORMAL"} (risk score {p:.2f})')
print(f'KNN (k=5):     {"AT RISK" if v else "NORMAL"}')
```

Test it:

```
python demo.py
python demo.py --country Pakistan --crop Maize --rain 494 --temp 26 --pest 60000
python demo.py --country India --crop "Rice, paddy" --rain 1083 --temp 25 --pest 40000
```

Crop names must match the dataset exactly (`Wheat`, `Maize`, `Potatoes`, `Rice, paddy`, `Sorghum`, `Soybeans`, `Cassava`, `Sweet potatoes`, `Yams`, `Plantains and others`). Print `d['cols']` to see exact names.

Prepare **3 demo cases** for the presentation (one clearly at-risk, one normal, one Pakistan case) and write the commands in your notes.

```
git add demo.py
git commit -m "Add command-line demo"
git push
```

## Step 1.9: Write your report parts

You write **Section 1 (Problem formulation)** and **Section 2 (Data)**. Use the text in section 0.1 for formulation. For Data include: source and link, rows before and after cleaning, duplicates removed, class balance, the EDA plots, the split (80/20 stratified, seed 42), and the feature list. Put your draft in `report_notes/section1_2.md` or send it to Member 4 who assembles the report.

## Phase 1 Definition of Done

- [ ] `prep.py` runs and prints sensible numbers
- [ ] `eda.py` ran, plots saved in `results/`
- [ ] `exp_extra.py` ran, `results/extra_results.csv` exists
- [ ] `demo.py` works with 3 prepared cases
- [ ] Report sections 1 and 2 drafted
- [ ] At least 8 commits from your own account over several days
- [ ] You can answer the viva questions below

## Phase 1 viva questions

- Why is the label defined per crop and not globally?
- Why remove duplicates before splitting?
- Why fit the scaler on training data only?
- What does one-hot encoding do, and why not just turn countries into numbers 1, 2, 3?
- Why is the yield column never a feature?
- Why is the Pakistan subset a better test of usefulness than the full test set?

---

# Phase 2: KNN From Scratch and Its Experiments (Member 2)

## What you must be able to explain in the viva

How KNN works, why distances need scaled features, Euclidean vs Manhattan, how k affects the result, why prediction is slow, and every line of your code.

## How KNN works (read this first)

KNN has no training. It just stores the training data. To predict a new row:

1. Compute the distance from the new row to every training row.
2. Take the k closest rows (the neighbours).
3. Look at their labels and take a majority vote.

- **Euclidean distance:** square root of the sum of squared differences.
- **Manhattan distance:** sum of absolute differences.
- **Small k** (like 1) is sensitive to noise, so it overfits. **Large k** smooths too much and may miss at-risk rows.
- **Tie rule:** with even k a tie is possible. We predict "at risk" on ties because missing a failure costs more than a false alarm. Write this in the report.
- **Cost:** each prediction compares against all ~22,000 training rows, so KNN is slow to predict.

## Step 2.1: Write the dummy-data test first (Day 1, while waiting for `prep.py`)

Create `test_knn.py`:

```python
import numpy as np
from knn import KNN

rng = np.random.default_rng(0)
X = rng.normal(size=(600, 5))
y = (X[:, 0] + X[:, 1] > 0).astype(int)
Xtr, ytr, Xte, yte = X[:500], y[:500], X[500:], y[500:]

for metric in ['euclidean', 'manhattan']:
    m = KNN(metric).fit(Xtr, ytr)
    nb = m.neighbors(Xte, 15)
    for k in [1, 3, 5, 15]:
        acc = (m.predict_from(nb, k) == yte).mean()
        print(metric, 'k =', k, 'accuracy =', round(acc, 3))
    assert nb.shape == (100, 15)
print('KNN dummy test finished')
```

On this easy dummy data, accuracy should be roughly 0.85 to 0.95 for k of 3 or more. If it is around 0.5, your code has a bug.

## Step 2.2: Write `knn.py` (Day 1 midday to afternoon)

Build it in pieces and commit after each:

1. Class with `fit` (store training data)
2. `neighbors` with Euclidean distance
3. Add Manhattan distance
4. `predict_from` and `predict`

**Design idea:** `neighbors()` finds the 15 nearest neighbours once. Then `predict_from(nb, k)` can reuse them for k = 1, 3, 5, 7, 11, 15 without recomputing distances. This makes the experiment about 6 times faster.

```python
import numpy as np


class KNN:
    def __init__(self, metric='euclidean'):
        self.metric = metric

    def fit(self, X, y):
        self.X = X.astype(np.float32)
        self.y = np.asarray(y)
        self.sq = (self.X ** 2).sum(1)
        return self

    def neighbors(self, Xq, kmax=15):
        # labels of the kmax nearest training rows for each query, sorted nearest first
        Xq = Xq.astype(np.float32)
        out = np.empty((len(Xq), kmax), dtype=self.y.dtype)
        chunk = 500 if self.metric == 'euclidean' else 8   # manhattan needs more memory per row
        for s in range(0, len(Xq), chunk):
            q = Xq[s:s + chunk]
            if self.metric == 'euclidean':
                D = (q ** 2).sum(1)[:, None] + self.sq[None, :] - 2 * q @ self.X.T
            else:
                D = np.abs(q[:, None, :] - self.X[None, :, :]).sum(2)
            idx = np.argpartition(D, kmax, axis=1)[:, :kmax]
            rows = np.arange(len(q))[:, None]
            order = np.argsort(D[rows, idx], axis=1)
            out[s:s + len(q)] = self.y[idx[rows, order]]
        return out

    def predict_from(self, nb, k):
        return (nb[:, :k].mean(1) >= 0.5).astype(int)      # ties go to 'at risk'

    def predict(self, Xq, k=5):
        return self.predict_from(self.neighbors(Xq, k), k)
```

Line-by-line meaning (you must explain these):

| Code | Meaning |
|---|---|
| `(q**2).sum(1)[:,None] + self.sq[None,:] - 2*q @ self.X.T` | The expansion of squared Euclidean distance `a^2 + b^2 - 2ab`, computed for many queries at once with matrix multiplication. Much faster than Python loops. The square root is skipped because it does not change the ordering. |
| `np.abs(q[:,None,:] - self.X[None,:,:]).sum(2)` | Manhattan distance using broadcasting. Uses more memory, so queries are processed in small chunks. |
| `np.argpartition(D, kmax)[:, :kmax]` | Finds the kmax smallest distances without fully sorting. |
| `np.argsort(D[rows, idx])` | Sorts just those kmax so nearest comes first. |
| `nb[:, :k].mean(1) >= 0.5` | Labels are 0/1, so the mean is the share of at-risk neighbours. At least half means predict at-risk. |

## Step 2.3: Run the dummy test

```
python test_knn.py
```

Fix bugs until it passes. Commit:

```
git add knn.py test_knn.py
git commit -m "Implement KNN with euclidean and manhattan neighbour search"
git push
```

## Step 2.4: Try it on real data (after `prep.py` is pushed)

```
git pull
```

Quick check in a Python shell or a small script:

```python
from prep import get_data
from knn import KNN
d = get_data()
m = KNN().fit(d['Xtr'], d['ytr'])
p = m.predict(d['Xte'][:500], 5)
print('accuracy on 500 test rows:', (p == d['yte'][:500]).mean())
```

It should be clearly above 0.75 (the share of the majority class). If it is exactly the baseline, check scaling and the label.

## Step 2.5: Write `exp_knn.py` (Day 2 morning)

```python
import os, time
import pandas as pd
from prep import get_data
from knn import KNN
from metrics import report

N_TEST = 2000          # use None for the whole test set if your laptop is fast enough
os.makedirs('results', exist_ok=True)
d = get_data()
Xte, yte = d['Xte'][:N_TEST], d['yte'][:N_TEST]
rows = []
for metric in ['euclidean', 'manhattan']:
    m = KNN(metric).fit(d['Xtr'], d['ytr'])
    t0 = time.time()
    nb = m.neighbors(Xte, 15)
    search_s = round(time.time() - t0, 1)
    for k in [1, 3, 5, 7, 11, 15]:
        r = report(yte, m.predict_from(nb, k))
        r.update(metric=metric, k=k, neighbour_search_sec=search_s)
        rows.append(r)
        print(metric, k, r['f1'])
pd.DataFrame(rows).to_csv('results/knn_results.csv', index=False)
```

This needs `metrics.py` from Member 4. Run:

```
python exp_knn.py
```

Manhattan is slower. If it takes more than 15 minutes, lower `N_TEST` to 1000 and write the sample size in the report.

## Step 2.6: Analyse your results (Day 2 afternoon)

Open `results/knn_results.csv`. Answer these in 5 to 8 sentences (they go in the report):

1. Which k gave the best F1, and which the best recall?
2. What happens to recall as k grows? (Usually drops, because the minority class gets outvoted.)
3. Euclidean vs Manhattan: which is better, and by how much?
4. How long did the neighbour search take for each metric?
5. How does the best KNN compare to the baseline and to Member 3's tree?

Write the best k and its numbers in your notes.

```
git add exp_knn.py results/knn_results.csv
git commit -m "Add KNN k-sweep and distance comparison"
git push
```

## Step 2.7: Write your report part

You write **Section 3 (KNN)**. Use this template and fill in your numbers:

> **3. K-Nearest Neighbours.** KNN stores the training set and classifies a query by majority vote among its k nearest training rows. We implemented it with NumPy. Squared Euclidean distances for a batch of queries are computed with the identity a² + b² − 2ab using matrix multiplication; Manhattan distances use broadcasting in small chunks to limit memory. The k nearest neighbours are found with `argpartition`, and ties in the vote are resolved toward the at-risk class because missing a failing season is costlier than a false alarm. Features are standardised using training statistics so that rainfall and pesticides do not dominate the distance. We evaluated k ∈ {1, 3, 5, 7, 11, 15} and two distance metrics on {N} test rows. The best configuration was {metric} with k = {k}, reaching F1 = {x} and recall = {y}, compared with {baseline F1 = 0} for the majority baseline. {2 to 3 sentences of your analysis.} Prediction is slow, O(n_train × d) per query, because there is no training phase: {time} seconds for {N} queries.

## Phase 2 Definition of Done

- [ ] `knn.py` passes `test_knn.py` and works on real data
- [ ] `results/knn_results.csv` exists with 12 rows (2 metrics × 6 values of k)
- [ ] Analysis notes written, best k and numbers recorded
- [ ] Report Section 3 drafted
- [ ] At least 8 commits from your own account over several days
- [ ] You can answer the viva questions below

## Phase 2 viva questions

- Why does KNN need scaled features?
- What is the difference between Euclidean and Manhattan distance?
- What happens with k = 1 vs k = 15?
- Why is KNN slow at prediction time but has no training time?
- Explain the line that computes distances with `@`.
- Why do ties go to the at-risk class?
- Why does recall often fall as k increases?

---

# Phase 3: Decision Tree From Scratch and Its Experiments (Member 3)

## What you must be able to explain in the viva

How a tree chooses a split, Gini vs entropy, how recursion builds the tree, stopping rules, overfitting, and every line of your code.

## How a Decision Tree works (read this first)

A tree repeatedly asks yes/no questions of the form "is feature j ≤ threshold t?":

1. Look at the rows in the current node. If it is pure (all one class), or the depth limit is reached, or there are too few rows, make it a **leaf** that predicts the majority class.
2. Otherwise, try every feature and every possible threshold. For each, compute how much the split **reduces impurity**.
3. Pick the split with the biggest reduction. Send rows with `x_j <= t` left and the rest right.
4. Repeat steps 1 to 3 on each side (recursion).

**Impurity measures** (p = share of class 1 in a node):

- **Gini** = 2·p·(1 − p). It is 0 for a pure node and 0.5 for a 50/50 node.
- **Entropy** = −p·log2(p) − (1 − p)·log2(1 − p). It is 0 for pure and 1 for 50/50.

**Gain** = impurity of parent − weighted average impurity of the two children.

**Overfitting:** a very deep tree memorises the training data. Training accuracy goes up, test accuracy stops improving or falls. That is why `max_depth` is a key parameter.

## Step 3.1: Write the dummy-data test first (Day 1, while waiting for `prep.py`)

Create `test_tree.py`:

```python
import numpy as np
from decision_tree import DecisionTree

rng = np.random.default_rng(0)
X = rng.normal(size=(800, 6))
y = ((X[:, 0] > 0.2) & (X[:, 1] < 0.5)).astype(int)    # a rule a tree can learn exactly
Xtr, ytr, Xte, yte = X[:600], y[:600], X[600:], y[600:]

for crit in ['gini', 'entropy']:
    for depth in [1, 2, 3, 6]:
        m = DecisionTree(crit, depth).fit(Xtr, ytr)
        print(crit, 'depth', depth, 'test accuracy', round((m.predict(Xte) == yte).mean(), 3))
print('Tree dummy test finished')
```

Since the true rule has two conditions, accuracy should be about 0.8 at depth 1, then jump to about 0.95 or higher at depth 2 and above. If it never improves, the split search has a bug.

## Step 3.2: Write `decision_tree.py` (Day 1 midday to afternoon)

Build it in this order, commit after each:

1. `impurity()` function
2. Class skeleton, `__init__`, `fit`
3. `_best_split()` (the hardest part, take your time)
4. `_build()` recursion
5. `_walk()`, `predict_proba()`, `predict()`

```python
import numpy as np


def impurity(p, criterion):
    # p = share of class 1; works on arrays
    if criterion == 'gini':
        return 2 * p * (1 - p)
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


class DecisionTree:
    def __init__(self, criterion='gini', max_depth=8, min_samples_split=10, min_leaf=5):
        self.criterion = criterion
        self.max_depth = max_depth or 10 ** 9
        self.min_samples_split = min_samples_split
        self.min_leaf = min_leaf

    def fit(self, X, y):
        self.root = self._build(X, np.asarray(y).astype(int), 0)
        return self

    def _best_split(self, X, y):
        n, d = X.shape
        parent = impurity(y.mean(), self.criterion)
        best_f, best_t, best_gain = None, None, 1e-9
        total_pos = y.sum()
        left_n = np.arange(1, n)
        right_n = n - left_n
        size_ok = (left_n >= self.min_leaf) & (right_n >= self.min_leaf)
        for j in range(d):
            order = np.argsort(X[:, j], kind='mergesort')
            xs, ys = X[order, j], y[order]
            valid = (xs[1:] != xs[:-1]) & size_ok
            if not valid.any():
                continue
            left_pos = np.cumsum(ys)[:-1]
            right_pos = total_pos - left_pos
            child = (left_n * impurity(left_pos / left_n, self.criterion) +
                     right_n * impurity(right_pos / right_n, self.criterion)) / n
            gain = np.where(valid, parent - child, -np.inf)
            k = int(gain.argmax())
            if gain[k] > best_gain:
                best_f, best_t, best_gain = j, (xs[k] + xs[k + 1]) / 2, gain[k]
        return best_f, best_t

    def _build(self, X, y, depth):
        p = y.mean()
        node = {'p': p}
        if depth >= self.max_depth or len(y) < self.min_samples_split or p in (0.0, 1.0):
            return node
        f, t = self._best_split(X, y)
        if f is None:
            return node
        m = X[:, f] <= t
        node.update(f=f, t=t, left=self._build(X[m], y[m], depth + 1),
                    right=self._build(X[~m], y[~m], depth + 1))
        return node

    def _walk(self, node, X, idx, out):
        if 'f' not in node:
            out[idx] = node['p']
            return
        m = X[idx, node['f']] <= node['t']
        self._walk(node['left'], X, idx[m], out)
        self._walk(node['right'], X, idx[~m], out)

    def predict_proba(self, X):
        out = np.zeros(len(X))
        self._walk(self.root, X, np.arange(len(X)), out)
        return out

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)
```

Line-by-line meaning (you must explain these, especially `_best_split`):

| Code | Meaning |
|---|---|
| `order = argsort(X[:, j])` | Sort the rows by feature j so that every threshold corresponds to a position in the sorted list. |
| `left_pos = cumsum(ys)[:-1]` | After sorting, the number of class-1 rows to the left of each possible cut. The right side is `total_pos - left_pos`. |
| `left_n = arange(1, n)` | If we cut after position i, the left side has i rows. |
| `valid = xs[1:] != xs[:-1]` | A cut is only possible between two different values. |
| `size_ok` | Both sides must have at least `min_leaf` rows. |
| `child = (left_n*imp_left + right_n*imp_right) / n` | Weighted average impurity of the two children, for **all** thresholds at once. |
| `gain = parent - child` | How much each cut reduces impurity. |
| `thr = (xs[k] + xs[k+1]) / 2` | Place the threshold halfway between two neighbouring values. |
| `_build` recursion | Stop if too deep, too small or pure. Otherwise split and build left and right subtrees. |
| `_walk` | Sends batches of rows down the tree together, instead of one at a time. |

Stopping parameters:

- `max_depth`: longest path allowed from the root.
- `min_samples_split`: do not split a node with fewer rows than this.
- `min_leaf`: every leaf must keep at least this many rows.

## Step 3.3: Run the dummy test

```
python test_tree.py
```

Commit sequence:

```
git commit -m "Add Gini and entropy impurity"
git commit -m "Implement vectorised best split search"
git commit -m "Add recursive tree building"
git commit -m "Add predict and predict_proba"
git commit -m "Add tree dummy-data test"
git push
```

## Step 3.4: Try it on real data (after `prep.py` is pushed)

```
git pull
```

```python
from prep import get_data
from decision_tree import DecisionTree
d = get_data()
m = DecisionTree('gini', 6).fit(d['Xtr'], d['ytr'])
print('train acc', (m.predict(d['Xtr']) == d['ytr']).mean())
print('test acc', (m.predict(d['Xte']) == d['yte']).mean())
```

Fitting should take seconds, not minutes. Test accuracy should be above 0.75. Learn to print the root split: `d['cols'][m.root['f']]` tells you which feature the tree considered most important. Write that in your notes; it is a good talking point.

## Step 3.5: Write `exp_tree.py` (Day 2 morning)

```python
import os, time
import pandas as pd
from prep import get_data
from decision_tree import DecisionTree
from metrics import report

os.makedirs('results', exist_ok=True)
d = get_data()
rows = []
for crit in ['gini', 'entropy']:
    for depth in [2, 3, 4, 6, 8, 10, 12, 16]:
        t0 = time.time()
        m = DecisionTree(crit, depth).fit(d['Xtr'], d['ytr'])
        fit_s = time.time() - t0
        t0 = time.time()
        p = m.predict(d['Xte'])
        pred_s = time.time() - t0
        r = report(d['yte'], p)
        r.update(criterion=crit, max_depth=depth,
                 train_acc=report(d['ytr'], m.predict(d['Xtr']))['accuracy'],
                 fit_sec=round(fit_s, 2), predict_sec=round(pred_s, 3))
        rows.append(r)
        print(crit, depth, r['f1'])
pd.DataFrame(rows).to_csv('results/tree_results.csv', index=False)
```

Needs `metrics.py` from Member 4. Run `python exp_tree.py`. It should finish in a few minutes.

## Step 3.6: Analyse your results (Day 2 afternoon)

Open `results/tree_results.csv`. Answer in 5 to 8 sentences:

1. Which depth gave the best test F1?
2. Compare `train_acc` and test accuracy as depth grows. At what depth does overfitting start? (Test stops improving while train keeps rising.)
3. Gini vs entropy: any real difference?
4. Training time and prediction time compared with KNN (tree: slow-ish to train, very fast to predict).
5. Which feature is at the root of the best tree?

```
git add exp_tree.py results/tree_results.csv
git commit -m "Add tree depth and criterion experiments"
git push
```

## Step 3.7: Write your report part

You write **Section 4 (Decision Tree)**. Template:

> **4. Decision Tree.** We implemented a binary decision tree (CART style). At each node every feature is sorted and all thresholds between distinct values are evaluated at once using cumulative class counts; the split with the largest decrease in impurity is chosen. We support Gini impurity, 2p(1−p), and entropy, −p log₂p − (1−p) log₂(1−p). Growth stops at `max_depth`, when a node has fewer than {10} samples, when a node is pure, or when a split would create a leaf with fewer than {5} samples. Leaves predict the majority class, and the leaf's class-1 share is used as a risk score. We evaluated depths {2, 3, 4, 6, 8, 10, 12, 16} for both criteria. The best configuration was {criterion} with depth {d}, with F1 = {x} and recall = {y}. Training accuracy rose to {z} at depth 16 while test F1 fell, showing overfitting. {Gini vs entropy conclusion.} The root split was on {feature}. Training took {t} s and prediction on {N} rows took {p} s, far faster than KNN prediction.

## Phase 3 Definition of Done

- [ ] `decision_tree.py` passes `test_tree.py` and works on real data
- [ ] `results/tree_results.csv` exists with 16 rows (2 criteria × 8 depths)
- [ ] Analysis notes written, best depth and numbers recorded, root feature noted
- [ ] Report Section 4 drafted
- [ ] At least 8 commits from your own account over several days
- [ ] You can answer the viva questions below

## Phase 3 viva questions

- How does the tree pick the best split?
- What is Gini impurity? What is entropy? Compute Gini for p = 0.25 by hand (answer: 0.375).
- What does `max_depth` do, and what happens if it is too large?
- Why does feature scaling not matter for a tree?
- Why sort the feature and use `cumsum`?
- What does each leaf store, and how do you get a prediction from a row?
- Why is prediction fast but training slow compared with KNN?

---

# Phase 4: Metrics, Baseline, Repo, K-Means, Plots, Sanity Check, README (Member 4)

You own the repo, the shared metrics code (needed by everyone), and the final assembly. **Push `metrics.py` by Day 1 midday.**

## What you must be able to explain in the viva

Accuracy, precision, recall, F1, the confusion matrix and why accuracy is misleading here, the baseline, how K-Means works, and how the experiments fit together.

## Step 4.1: Do Part 0.3 and 0.5 (Day 1 morning)

You create the private repo, add collaborators, create the folder structure, `requirements.txt` and `.gitignore`, and push. Help anyone who is stuck with Git.

## Step 4.2: Write `metrics.py` (Day 1 morning, push before midday)

```python
import numpy as np


def confusion(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return (int(((y == 0) & (p == 0)).sum()), int(((y == 0) & (p == 1)).sum()),
            int(((y == 1) & (p == 0)).sum()), int(((y == 1) & (p == 1)).sum()))  # tn, fp, fn, tp


def report(y, p):
    tn, fp, fn, tp = confusion(y, p)
    acc = (tn + tp) / len(y)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(accuracy=round(acc, 4), precision=round(prec, 4), recall=round(rec, 4),
                f1=round(f1, 4), tn=tn, fp=fp, fn=fn, tp=tp)


class MajorityBaseline:
    def fit(self, X, y):
        self.c = int(np.mean(y) >= 0.5)
        return self

    def predict(self, X):
        return np.full(len(X), self.c)
```

Metric meanings (learn these, they are asked in every viva):

| Term | Formula | Meaning here |
|---|---|---|
| TP | predicted at-risk, truly at-risk | correct warning |
| FP | predicted at-risk, actually normal | false alarm |
| FN | predicted normal, actually at-risk | **missed failure** (worst error) |
| TN | predicted normal, actually normal | correct |
| Accuracy | (TP + TN) / all | misleading: predicting "normal" always gives about 75% |
| Precision | TP / (TP + FP) | of the warnings, how many were real |
| Recall | TP / (TP + FN) | of the real failures, how many we caught |
| F1 | 2·P·R / (P + R) | balance of precision and recall |

Quick self-test:

```python
from metrics import report
print(report([1, 0, 1, 0, 1, 0], [1, 0, 0, 0, 1, 1]))
# expect tp=2, fp=1, fn=1, tn=2, precision 0.6667, recall 0.6667, f1 0.6667, accuracy 0.6667
```

Commit and push:

```
git add metrics.py
git commit -m "Add confusion matrix, metrics report and majority baseline"
git push
```

Tell the group: "metrics.py is pushed".

## Step 4.3: README skeleton (Day 1 afternoon)

Create `README.md`:

```
# Crop Failure Risk Prediction
CS220 Artificial Intelligence, Fall 2026
Group members: <names and roll numbers>

## Problem
Predict whether a crop season is at risk of failure (yield in the bottom 25% for that crop)
from rainfall, temperature, pesticides, crop and country. Binary classification.

## Data
Kaggle crop yield dataset: <link>. File data/yield_df.csv is included.

## Methods (all implemented from scratch with NumPy)
KNN (Euclidean and Manhattan), Decision Tree (Gini and entropy), K-Means, majority baseline.

## How to run
pip install -r requirements.txt
python prep.py
python eda.py
python exp_knn.py
python exp_tree.py
python exp_extra.py
python exp_kmeans.py
python make_plots.py
python demo.py --country Pakistan --crop Wheat --rain 494 --temp 25 --pest 60000

## Results
<paste final tables here on Day 3>

## Team contributions
<who did what>

## AI-tool disclosure
<see report>
```

```
git add README.md
git commit -m "Add README skeleton"
git push
```

## Step 4.4: Write `kmeans.py` (Day 1 afternoon, optional but recommended)

**How K-Means works:** pick k random rows as centres; assign every row to its nearest centre; move each centre to the mean of its assigned rows; repeat until the centres stop moving. It is unsupervised: it never sees the labels. We use it to ask "do natural clusters in the weather and farm data line up with failure risk?"

```python
import numpy as np


def _d2(X, C):
    return (X ** 2).sum(1)[:, None] + (C ** 2).sum(1)[None, :] - 2 * X @ C.T


class KMeans:
    def __init__(self, k=3, n_iter=100, tol=1e-4, n_init=3, seed=0):
        self.k, self.n_iter, self.tol, self.n_init, self.seed = k, n_iter, tol, n_init, seed

    def _run(self, X, rng):
        C = X[rng.choice(len(X), self.k, replace=False)].astype(float)
        for _ in range(self.n_iter):
            lab = _d2(X, C).argmin(1)
            newC = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(self.k)])
            shift = np.abs(newC - C).max()
            C = newC
            if shift < self.tol:
                break
        return C, _d2(X, C).min(1).sum()

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        best = None
        for _ in range(self.n_init):          # keep the run with the lowest inertia
            C, inertia = self._run(X, rng)
            if best is None or inertia < best[1]:
                best = (C, inertia)
        self.centers, self.inertia = best
        return self

    def predict(self, X):
        return _d2(X, self.centers).argmin(1)


def silhouette(X, lab, n=1500, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(n, len(X)), replace=False)
    Xs, ls = X[idx], lab[idx]
    D = np.sqrt(np.maximum(_d2(Xs, Xs), 0))
    s = []
    for i in range(len(Xs)):
        same = ls == ls[i]
        same[i] = False
        if not same.any():
            continue
        a = D[i, same].mean()
        b = min(D[i, ls == c].mean() for c in np.unique(ls) if c != ls[i])
        s.append((b - a) / max(a, b))
    return float(np.mean(s))
```

Terms:

- **Inertia:** sum of squared distances of rows to their cluster centre. Lower is tighter. Plotting it against k gives the **elbow** plot.
- **n_init = 3:** run 3 random starts and keep the best, because K-Means can get stuck in a bad solution.
- **Silhouette:** how well each row fits its own cluster compared with the next nearest cluster. From −1 to 1, higher is better. Computed on a sample of 1,500 rows to keep it fast.

Quick test on dummy data:

```python
import numpy as np
from kmeans import KMeans
rng = np.random.default_rng(0)
X = np.vstack([rng.normal(0, 1, (100, 2)), rng.normal(6, 1, (100, 2))])
km = KMeans(2).fit(X)
print(km.centers)   # should be near (0,0) and (6,6)
```

```
git add kmeans.py
git commit -m "Implement K-Means with silhouette score"
git push
```

## Step 4.5: Write `exp_kmeans.py` (Day 2 afternoon)

```python
import os
import numpy as np
import pandas as pd
from prep import get_data
from kmeans import KMeans, silhouette
from metrics import report

os.makedirs('results', exist_ok=True)
d = get_data(use_area=False)
Xtr, ytr, Xte, yte = d['Xtr'], d['ytr'], d['Xte'], d['yte']
rows = []
for k in range(2, 9):
    km = KMeans(k).fit(Xtr)
    lab = km.predict(Xtr)
    # a cluster is called 'at risk' if its failure rate is above the overall failure rate
    cmap = np.array([int(ytr[lab == j].mean() > ytr.mean()) if (lab == j).any() else 0 for j in range(k)])
    r = report(yte, cmap[km.predict(Xte)])
    r.update(k=k, inertia=round(km.inertia, 1), silhouette=round(silhouette(Xtr, lab), 3))
    rows.append(r)
    print(k, r['f1'], r['silhouette'])
pd.DataFrame(rows).to_csv('results/kmeans_results.csv', index=False)
```

Run `python exp_kmeans.py`. Write 4 to 6 sentences: where is the elbow, which k has the best silhouette, and how well do clusters recover risk compared with KNN and the tree (expect worse, because K-Means never saw the labels). Commit:

```
git add exp_kmeans.py results/kmeans_results.csv
git commit -m "Add K-Means experiment"
git push
```

If you are out of time, skip K-Means and say so honestly in the report. KNN and the tree are the required parts.

## Step 4.6: Write `sanity_sklearn.py` (Day 2 morning)

This is only a **check** that your teammates' code is correct, not part of the solution.

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score
from prep import get_data

d = get_data()
knn = KNeighborsClassifier(5).fit(d['Xtr'], d['ytr'])
tree = DecisionTreeClassifier(max_depth=8, random_state=0).fit(d['Xtr'], d['ytr'])
print('sklearn KNN k=5 F1:', f1_score(d['yte'], knn.predict(d['Xte'])))
print('sklearn Tree depth 8 F1:', f1_score(d['yte'], tree.predict(d['Xte'])))
```

Compare with the F1 from `knn_results.csv` (euclidean, k=5) and `tree_results.csv` (gini, depth 8). **Note:** your KNN uses the whole test set or a 2,000-row subset, so differences of about 0.02 are normal. If the gap is large (for example 0.10), tell Member 2 or 3: there is a bug. Record the comparison in the report as a validation of the implementations.

```
git add sanity_sklearn.py
git commit -m "Add scikit-learn sanity check"
git push
```

## Step 4.7: Write `make_plots.py` (Day 2 afternoon, after all CSVs exist)

```python
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.makedirs('results', exist_ok=True)

k = pd.read_csv('results/knn_results.csv')
for m, g in k.groupby('metric'):
    plt.plot(g['k'], g['f1'], marker='o', label=m)
plt.xlabel('k'); plt.ylabel('F1 (at-risk class)'); plt.title('KNN: F1 vs k'); plt.legend()
plt.savefig('results/knn_f1_vs_k.png', dpi=150); plt.close('all')

t = pd.read_csv('results/tree_results.csv')
for c, g in t.groupby('criterion'):
    plt.plot(g['max_depth'], g['f1'], marker='o', label=c + ' test F1')
    plt.plot(g['max_depth'], g['train_acc'], linestyle='--', label=c + ' train accuracy')
plt.xlabel('max_depth'); plt.title('Decision Tree: depth vs performance'); plt.legend()
plt.savefig('results/tree_depth.png', dpi=150); plt.close('all')

if os.path.exists('results/kmeans_results.csv'):
    km = pd.read_csv('results/kmeans_results.csv')
    plt.plot(km['k'], km['inertia'], marker='o')
    plt.xlabel('k'); plt.ylabel('inertia'); plt.title('K-Means elbow')
    plt.savefig('results/kmeans_elbow.png', dpi=150); plt.close('all')
print('plots saved in results/')
```

Run `python make_plots.py`, open the three PNGs, check the labels are readable.

```
git add make_plots.py results/*.png
git commit -m "Add result plots"
git push
```

## Step 4.8: Build the final comparison table (Day 2 evening)

Make one table for the report and presentation. Fill it from the CSVs:

| Model | Setting | Accuracy | Precision | Recall | F1 | Time |
|---|---|---|---|---|---|---|
| Majority baseline | always "normal" | | | | | |
| KNN | best metric and k | | | | | |
| Decision Tree | best criterion and depth | | | | | |
| K-Means | best k | | | | | |
| sklearn KNN / Tree | sanity check | | | | | |

Take the baseline numbers from `results/extra_results.csv` (columns `baseline_*`). Put this table in the README Results section.

## Step 4.9: Assemble the report (Day 3, you are the editor)

Collect the sections:

| Section | Written by |
|---|---|
| 1. Problem formulation | Member 1 |
| 2. Data | Member 1 |
| 3. KNN | Member 2 |
| 4. Decision Tree | Member 3 |
| 5. K-Means | Member 4 |
| 6. Experiments and results (tables, plots, analysis) | All, each their own part |
| 7. Limitations | All (text in Part 5) |
| 8. Conclusion | Member 4 |
| 9. Who did what | Member 4 (table in Part 5) |
| 10. AI-tool disclosure | Member 4 with everyone's input (table in Part 5) |

Put everything in one document (Word or Google Docs), **5 to 8 pages**, and export to PDF as `report.pdf`. Commit the PDF to the repo.

**Section 5 (K-Means) template:**

> **5. K-Means.** K-Means partitions the training rows into k clusters by alternating between assigning each row to its nearest centre and moving each centre to the mean of its rows, until the centres move less than 1e-4 or 100 iterations pass. We run 3 random starts and keep the lowest inertia. We swept k from 2 to 8 and plotted inertia (elbow) and silhouette score. Since K-Means ignores labels, we turned it into a classifier by labelling a cluster "at risk" when its failure rate exceeds the overall failure rate. The best result was k = {k} with F1 = {x}, clearly below KNN and the tree, which shows that natural groupings in the weather features only partly reflect failure risk. {1 to 2 sentences of insight.}

**Section 8 (Conclusion) template:**

> We formulated crop-failure risk as binary classification with a per-crop yield threshold and implemented KNN, a Decision Tree and K-Means from scratch. The best model was {model} (F1 = {x}), compared with 0 for the majority baseline whose accuracy of about 75% is misleading. On Pakistan and neighbouring countries the best model reached F1 = {y}. Results were validated against scikit-learn. The main limitation is that weather features are country-year averages. Future work: finer-resolution weather data, class weighting, and combining K-Means clusters with the other models.

## Step 4.10: Fill in README results (Day 3)

Paste the final comparison table and the Pakistan results into the README. Check that someone can follow it from a fresh clone.

## Phase 4 Definition of Done

- [ ] Repo created, private, structure pushed
- [ ] `metrics.py` pushed on Day 1 and tested
- [ ] `kmeans.py` and `exp_kmeans.py` done (or honestly skipped and noted)
- [ ] `sanity_sklearn.py` run and compared
- [ ] `make_plots.py` run, 3 PNGs exist
- [ ] Final comparison table built
- [ ] README complete
- [ ] Report assembled and exported as PDF
- [ ] At least 8 commits from your own account over several days
- [ ] You can answer the viva questions below

## Phase 4 viva questions

- Why is accuracy misleading here? What would a model that always says "normal" score?
- Define precision, recall and F1. Which matters most for crop failure, and why?
- Explain the confusion matrix with this project's meaning of each cell.
- How does K-Means work? What is inertia? How do you choose k?
- How did you turn K-Means clusters into predictions?
- Why does K-Means do worse than KNN and the tree?
- Why compare with scikit-learn if you wrote everything yourselves?

---

# Part 5: Final Integration Day (everyone, Day 3)

## 5.1 Morning: run everything from a fresh clone

One person (not the repo owner) tests the whole pipeline on a clean copy. This is exactly what the examiner will do.

```
git clone https://github.com/<owner-username>/cs220-crop-risk.git test-copy
cd test-copy
python -m venv .venv
.venv\Scripts\activate          (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python prep.py
python eda.py
python exp_knn.py
python exp_tree.py
python exp_extra.py
python exp_kmeans.py
python make_plots.py
python demo.py --country Pakistan --crop Wheat --rain 494 --temp 25 --pest 60000
```

Fix anything that crashes. Delete the `test-copy` folder after.

## 5.2 Collect the numbers

Open the CSVs in `results/` and agree on the **final numbers** in one shared table. All report and slide numbers must come from the same run. **Do not re-run experiments after this point** unless you update every number.

## 5.3 Limitations section (copy into the report, adjust)

- Rainfall and temperature are yearly **country averages**, so they do not vary between crops or between regions inside a country. This limits how much weather alone can explain yield.
- The 25% cutoff is a design choice, so about 25% of rows are positive by construction. A different cutoff (for example 20% or 30%) would change the results.
- The label threshold is computed on the whole cleaned dataset before splitting. A stricter setup would compute it from training rows only.
- One-hot country columns carry a lot of weight in KNN distances. We report a no-country ablation to show this.
- KNN experiments were run on a subset of {N} test rows to keep Manhattan distance fast.
- Years are not used as a feature and we did not split by time, so the model is not tested on predicting future seasons.
- Single random split (seed 42). With more time we would use k-fold cross-validation.

## 5.4 Who-did-what table (copy into the report, fill names)

| Member | Name and roll no. | Code | Experiments | Report sections |
|---|---|---|---|---|
| 1 | | prep.py, eda.py, exp_extra.py, demo.py | ablations, Pakistan subset | 1, 2 |
| 2 | | knn.py, test_knn.py, exp_knn.py | k sweep, distance comparison | 3 |
| 3 | | decision_tree.py, test_tree.py, exp_tree.py | depth sweep, Gini vs entropy | 4 |
| 4 | | metrics.py, kmeans.py, exp_kmeans.py, make_plots.py, sanity_sklearn.py, README | baseline, K-Means, sklearn check | 5, 8, 9, 10 |

## 5.5 AI-tool disclosure (copy into the report, be honest)

Each member adds their own rows. Say **which tool, for what, and what you changed**.

| Member | Tool | Used for | What we changed or checked |
|---|---|---|---|
| e.g. all | Claude | Project planning, reference code for the algorithms and experiment scripts, this manual | Retyped and rewrote our own files, tested against scikit-learn, fixed bugs ourselves, can explain every line |
| 1 | | | |
| 2 | | | |
| 3 | | | |
| 4 | | | |

Undisclosed AI use is penalised. Work you cannot explain counts as not yours.

## 5.6 Presentation (10 to 12 minutes, all members present)

| Slide | Content | Speaker | Time |
|---|---|---|---|
| 1 | Title, team, problem: why crop failure risk | Member 1 | 1 min |
| 2 | Formulation: features, label rule, leakage rule, class balance plot | Member 1 | 1.5 min |
| 3 | Data cleaning: duplicates, split, scaling | Member 1 | 1 min |
| 4 | KNN: idea, distance, k sweep plot, best result | Member 2 | 2 min |
| 5 | Decision Tree: split rule, depth plot, overfitting, best result | Member 3 | 2 min |
| 6 | K-Means: elbow plot, clusters vs risk | Member 4 | 1 min |
| 7 | Comparison table: baseline vs KNN vs Tree vs K-Means, sklearn check | Member 4 | 1.5 min |
| 8 | Pakistan results, ablations, limitations | Member 1 | 1 min |
| 9 | Live demo: 3 cases | Member 1 and 2 | 1.5 min |
| 10 | Conclusion and future work | Member 4 | 0.5 min |

Tips:

- Rehearse out loud, with a timer, at least twice.
- Put pictures and numbers on slides, not paragraphs.
- Prepare a **backup**: screenshots of the demo output in case the laptop fails.
- Make the repo **public** on the morning of the demo, not before.

## 5.7 Viva preparation (30 minutes, everyone)

Sit together and do a round: each member opens **another member's file** and explains it line by line to the group. The examiner can ask any member about any part. Also run through every "viva questions" list in Phases 1 to 4.

Extra common questions:

- Why did you choose this problem and these techniques?
- What would you change with more time?
- What is the difference between training and test data, and what is data leakage?
- Your KNN got F1 = x. Is that good? Compared with what? (Answer: compared with the baseline.)
- Which parts did you write yourself and where did you use AI?

## 5.8 Final submission checklist

- [ ] Repo contains: source code, README (problem, how to run, results), dataset (or link), report PDF
- [ ] `git log --format='%an' | sort | uniq -c` shows all 4 members with real commits over several days
- [ ] Demo runs from a fresh clone
- [ ] Baseline plus at least 2 approaches compared with numbers (time, F1, recall, accuracy)
- [ ] Report is 5 to 8 pages with formulation, method, experiments, limitations, who-did-what table, AI disclosure
- [ ] Every member can explain every file
- [ ] Repo is made **public** on demo day (not earlier)

---

# Appendix A: Troubleshooting

| Problem | Likely cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'pandas'` | Virtual environment is not activated, or packages not installed. Activate it and run `pip install -r requirements.txt`. |
| `KeyError: 'hg/ha_yield'` or similar | Column names in your CSV differ. Print `pd.read_csv('data/yield_df.csv').columns` and edit the rename line and `NUM` in `prep.py`. |
| `FileNotFoundError: data/yield_df.csv` | Run scripts from the repo root folder, and check the file name. |
| `MemoryError` in KNN | Lower the chunk size in `neighbors` (for example 200 Euclidean, 4 Manhattan), or use `N_TEST = 1000`. |
| KNN experiment takes forever | Lower `N_TEST`. Manhattan is much slower than Euclidean. |
| Tree fitting is very slow | Reduce the largest depth to 12, or check that `max_depth` is actually being applied. |
| All models give F1 = 0 | The model predicts "normal" for everything. Check the label (about 25% ones), check for a bug in scaling, and check that you did not shuffle X and y separately. |
| F1 is wildly high (above 0.95) | Suspect **leakage**: yield was used as a feature, or duplicates leaked. Check `d['cols']` has no yield column. |
| Your F1 is far below the sklearn F1 | A bug in your code. Compare on the dummy tests, then on a small sample. |
| `git push` rejected | Run `git pull --rebase`, then push again. |
| Merge conflict | Two people edited the same file. Keep to your own files. If it happens, fix the conflict markers (`<<<<<<<`) together, then `git add`, `git rebase --continue`. |
| Commits show a different name or no avatar | Your Git email does not match GitHub. Fix with `git config --global user.email`, and future commits will count. |
| Division warning in entropy | Normal: `np.clip` handles zeros. Only worry if results are `nan`. |

# Appendix B: Git cheat sheet

```
git status                         what changed
git add <file>                     stage a file
git commit -m "message"            save a commit
git pull --rebase                  get others' work first
git push                           upload your commits
git log --oneline                  list commits
git log --format='%an' | sort | uniq -c    commits per author
```

Good commit messages say what changed: `Implement vectorised best split search`, `Add k sweep experiment`, `Fix tie handling in KNN vote`. Bad ones: `update`, `final`, `asdf`.

# Appendix C: Glossary

| Term | Meaning |
|---|---|
| Classification | Predicting a category (at risk or normal) from features |
| Feature | An input column (rainfall, temperature, ...) |
| Label | The answer we want to predict (at risk = 1) |
| Train / test split | Learn on one part, measure on unseen rows |
| Stratified | Each split keeps the same class proportions |
| Leakage | Information the model should not have gets into training (for example the yield) |
| One-hot encoding | Turn a category into 0/1 columns |
| Standardisation | Subtract the mean, divide by the standard deviation |
| Overfitting | Memorising training data, doing worse on new data |
| Baseline | A trivial model you must beat (always predict the majority class) |
| Inertia | Sum of squared distances to cluster centres (K-Means) |
| Silhouette | How well rows fit their own cluster versus the next nearest (−1 to 1) |
