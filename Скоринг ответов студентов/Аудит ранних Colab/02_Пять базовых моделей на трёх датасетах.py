import numpy as np
import pandas as pd
from pathlib import Path
if not Path('benchmark_inputs.csv.gz').exists():
    from google.colab import files
    files.upload()
data = pd.read_csv('benchmark_inputs.csv.gz',dtype={'student':str,'item':str})
rows = []
def difficulty(reference, items):
    agg = reference.groupby('item').target.agg(['sum','size'])
    prior = reference.target.mean()
    return items.map((agg['sum']+20*prior)/(agg['size']+20)).fillna(prior).to_numpy()

for dataset, g in data.groupby('dataset'):
    g = g.reset_index(drop=True)
    people = np.random.default_rng(42).permutation(sorted(g.student.unique()))
    folds = g.student.map(dict(zip(people,np.arange(len(people))%3)))
    for fold in range(3):
        train, test = g[folds!=fold].copy(), g[folds==fold].copy()
        assert set(train.student).isdisjoint(test.student)
        p0 = train.target.mean()
        p_item = difficulty(train,test.item)
        halves = np.random.default_rng(43).permutation(sorted(train.student.unique()))[::2]
        side = train.student.isin(halves)
        train_prior = np.empty(len(train))
        for mask in [side,~side]:
            train_prior[mask] = difficulty(train[~mask],train.loc[mask,'item'])
        def features(frame, p):
            return np.column_stack([np.ones(len(frame)),np.log1p(frame.prior_count),np.log(p/(1-p))])
        X, T = features(train,train_prior), features(test,p_item)
        y = train.target.to_numpy()
        beta = np.zeros(3)
        for _ in range(30):
            prob = 1/(1+np.exp(-X@beta))
            step = np.linalg.solve((X.T*(prob*(1-prob)))@X+np.eye(3), X.T@(prob-y)+beta)
            beta -= step
            if max(abs(step))<1e-8: break
        # A histogram classifier estimates success in difficulty and practice-count bins.
        def bins(x):
            return np.digitize(x[:,1],np.log1p([1,5,20,100]))*10+np.digitize(x[:,2],[-2,-1,0,1,2])
        b, bt = bins(X),bins(T)
        hist = (np.bincount(b,weights=y,minlength=50)+20*p0)/(np.bincount(b,minlength=50)+20)
        # Gaussian naive Bayes with a variance floor for both numeric features.
        logp = []
        for outcome in [0,1]:
            group = X[y==outcome,1:]
            var = group.var(axis=0).clip(.05)
            logp.append(np.log(len(group)/len(X))-.5*(np.log(var)+(T[:,1:]-group.mean(axis=0))**2/var).sum(axis=1))
        results = {'global':np.full(len(test),p0), 'item':p_item, 'logistic':1/(1+np.exp(-T@beta)),
                   'histogram':hist[bt], 'gaussian_nb':1/(1+np.exp(np.clip(logp[0]-logp[1],-50,50)))}
        for model,p in results.items():
            p = p.clip(1e-7,1-1e-7)
            loss = -np.where(test.target,np.log(p),np.log1p(-p))
            rows.append([dataset,fold,model,len(test),test.student.nunique(),loss.sum(),sum((p-test.target)**2)])
scores = pd.DataFrame(rows,columns=['dataset','fold','model','n','students','loss_sum','brier_sum'])
s = scores.groupby(['dataset','model']).sum(numeric_only=True)
s['logloss'],s['brier'] = s.loss_sum/s.n,s.brier_sum/s.n
print(s[['n','students','logloss','brier']].round(5).to_string())
s[['n','students','logloss','brier']].to_csv('benchmark_results.csv')
