# Imports
import numpy as np
import pandas as pd

Data_Loc = 'data/yield_df.csv'
NEIGHBOURS = ['Pakistan', 'India', 'Afghanistan', 'Iran', 'China', 'Bangladesh', 'Nepal', 'Sri Lanka']
NUM = ['average_rain_fall_mm_per_year', 'avg_temp', 'pesticides_tonnes']  # order matters for demo.py


def load_clean():
    df = pd.read_csv(Data_Loc)
    df = df.drop(columns=[c for c in df.columns if c.startswith('Unnamed')])
    df = df.rename(columns={'hg/ha_yield': 'yield'})
    df = df.dropna().drop_duplicates().reset_index(drop=True)   # remove duplicates BEFORE splitting
    q25 = df.groupby('Item')['yield'].transform(lambda s: s.quantile(0.25))
    df['label'] = (df['yield'] <= q25).astype(int)               # 1 = at risk of failure
    return df                                                    # yield is never used as a feature


def stratified_split(y, test_frac=0.2, seed=42):
    rng = np.random.default_rng(seed)
    tr, te = [], []    # Training Indices, Testing Indices
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n = int(len(idx) * test_frac)
        te += list(idx[:n])  # testing
        tr += list(idx[n:])  # training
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
    return dict(X=X, y=y, Xtr=X[tr], ytr=y[tr], Xte=X[te], yte=y[te],nb_te=df['Area'].iloc[te].isin(NEIGHBOURS).values,cols=num + list(cat.columns), mu=mu, sd=sd, df=df)


if __name__ == '__main__':
    d = get_data()
    df = d['df']
    print('rows after cleaning:', len(df), '| at-risk share:', round(df['label'].mean(), 3))
    print('neighbours found:', sorted(set(df['Area']) & set(NEIGHBOURS)))
    print('train/test shapes:', d['Xtr'].shape, d['Xte'].shape)