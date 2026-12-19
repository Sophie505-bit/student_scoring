import numpy as np
import pandas as pd
source = "https://raw.githubusercontent.com/thomaswp/CSEDM2019-Data-Challenge/6e7a1f6463d6343bd0c063fdeacf9cf9147e5073/Example/cv_predict.csv"
data = pd.read_csv(source).sort_values("StartOrder").copy()
assert not data.duplicated(["SubjectID","ProblemID"]).any() and data.StartOrder.is_unique
assert data.groupby("SubjectID").fold.nunique().eq(1).all()
print(data.shape)
print(data[["SubjectID","ProblemID","StartOrder","Attempts","UsedHint","EverCorrect","FirstCorrect"]].head().to_string(index=False))

# Считаем только ранее начатые задания, представленные в Example.
data["prior_starts"] = data.groupby("SubjectID").cumcount()
data["target"] = np.nan
sent = data.Attempts.gt(0)
no_hint = sent & ~data.UsedHint
data.loc[no_hint, "target"] = data.loc[no_hint, "FirstCorrect"].astype(int)
# Если ни одна программа не прошла тесты, первая также была неверной.
data.loc[sent & ~data.EverCorrect,"target"] = 0
# При единственной отправке её результат совпадает с итогом тестов.
single = data.Attempts.eq(1)
data.loc[single,"target"] = data.loc[single,"EverCorrect"].astype(int)
assert (data.loc[no_hint,"target"] == data.loc[no_hint,"FirstCorrect"]).all()
attempts = data.dropna(subset=["target"]).copy()
print("Всего строк / без отправок / неоднозначные / с меткой:",len(data),(~sent).sum(),
      (sent & data.target.isna()).sum(),len(attempts))
print("Верные первые отправки:",int(attempts.target.sum()))
print("Студенты / задания:",attempts.SubjectID.nunique(),attempts.ProblemID.nunique())
print("Строк с ≥20 ранее начатыми заданиями:",(attempts.prior_starts>=20).sum())

def predict(train, test, columns):
    vocab = pd.Index(train.ProblemID.unique())
    def design(frame):
        ids = vocab.get_indexer(frame.ProblemID)
        task = (ids[:,None] == np.arange(len(vocab))).astype(float)
        counts = np.log1p(frame[columns].to_numpy(float))
        return np.column_stack((np.ones(len(frame)), counts, task))
    x = design(train)
    y = train.target.to_numpy(float)
    w = np.zeros(x.shape[1])
    penalty = np.ones(len(w))
    penalty[0] = 0
    def objective(weights):
        z = x @ weights
        return (np.logaddexp(0,z)-y*z).sum() + (penalty*weights**2).sum()/2
    for _ in range(100):
        p = np.exp(-np.logaddexp(0,-(x@w)))
        gradient = x.T@(p-y) + penalty*w
        if np.max(abs(gradient)) < 1e-6:
            break
        hessian = x.T@((p*(1-p))[:,None]*x) + np.diag(penalty)
        step = np.linalg.solve(hessian,gradient)
        rate = 1.
        while objective(w-rate*step) > objective(w) and rate > 1e-7:
            rate *= .5
        w -= rate*step
    else:
        raise RuntimeError("Модель не сошлась")
    return np.exp(-np.logaddexp(0,-(design(test)@w)))

def evaluate(g):
    y = g.target.to_numpy()
    loss = {}
    for name in ["task","history"]:
        p = g[name].to_numpy().clip(1e-10,1-1e-10)
        loss[name] = -np.where(y,np.log(p),np.log1p(-p))
        n,m = y.sum(),(1-y).sum()
        auc = (pd.Series(p).rank()[y==1].sum()-n*(n+1)/2)/(n*m) if n*m else np.nan
        print(name,"log loss / Brier / ROC-AUC",loss[name].mean(), ((p-y)**2).mean(),auc)
    delta = loss["history"] - loss["task"]
    by_user = pd.Series(delta).groupby(g.SubjectID.to_numpy()).agg(["sum","size"]).to_numpy()
    ix = np.random.default_rng(42).integers(len(by_user),size=(2000,len(by_user)))
    sums,counts = by_user[ix].sum(axis=1).T
    print("Разница log loss и парный 95%-й интервал по студентам:",delta.mean(),np.quantile(sums/counts,[.025,.975]))

for fold in sorted(attempts.fold.unique()):
    test = attempts.fold.eq(fold)
    train = attempts.loc[~test]
    for name,cols in [("task",[]),("history",["prior_starts"])]:
        attempts.loc[test,name] = predict(train,attempts.loc[test],cols)
assert np.isfinite(attempts[["task","history"]]).all().all()
evaluate(attempts)
attempts[["SubjectID","ProblemID","StartOrder","target","prior_starts","fold","task","history"]].to_csv("itap_example_predictions.csv",index=False)