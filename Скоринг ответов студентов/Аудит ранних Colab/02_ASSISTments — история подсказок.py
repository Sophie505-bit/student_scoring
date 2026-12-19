import numpy as np
import pandas as pd
source="https://raw.githubusercontent.com/CAHLR/pyBKT-examples/fc592907f41dfa0e71742ed1d24f1f6df08e1ad1/data/as.csv"
cols=["user_id","order_id","problem_id","original","correct","first_action","hint_count"]
raw=pd.read_csv(source,encoding="latin1",usecols=cols)
assert raw.notna().all().all()
assert raw.groupby("order_id")[cols].nunique().max().max()==1
e=raw.drop_duplicates("order_id").sort_values("order_id").copy()
print("Строк источника, взаимодействий, студентов:",len(raw),len(e),e.user_id.nunique())
print(e.head().to_string(index=False))
e["answer"]=e.first_action.eq(0).astype(int)
e["successful"]=e.answer*e.correct
e["n"]=e.groupby("user_id").cumcount()
for field in ["answer","successful","hint_count"]:
    e["prev_"+field]=e.groupby("user_id")[field].cumsum()-e[field]
first=~e.duplicated(["user_id","problem_id"])
d=e[first & e.original.eq(1) & e.answer.eq(1)].copy()
d["rate"]=(1+d.prev_successful)/(2+d.prev_answer)
d["experience"]=np.log1p(d.prev_answer)
d["hint_rate"]=np.log1p(d.prev_hint_count/(1+d.n))
print("Цели, студенты, задания, доля верных:",len(d),d.user_id.nunique(),d.problem_id.nunique(),d.correct.mean())


users=np.random.default_rng(42).permutation(sorted(d.user_id.unique()))
d["fold"]=d.user_id.map({u:i%5 for i,u in enumerate(users)})
for fold in range(5):
    test=d.fold.eq(fold)
    train=d.loc[~test]
    assert set(train.user_id).isdisjoint(d.loc[test,"user_id"])
    # Словарь заданий строится только по студентам обучающей части.
    # Одна поправка на каждое задание. Блочный метод Ньютона с L2.
    vocab=pd.Index(train.problem_id.unique())
    ids=vocab.get_indexer(train.problem_id)+1
    held=vocab.get_indexer(d.loc[test,"problem_id"])+1
    y=train.correct.to_numpy()
    for name,cols in [("base",["rate","experience"]),("hints",["rate","experience","hint_rate"])]:
        def design(g): return np.column_stack((np.ones(len(g)),g[cols].to_numpy()))
        x=design(train)
        w=np.zeros(x.shape[1]); b=np.zeros(len(vocab)+1)
        penalty=np.r_[0.,np.ones(len(w)-1)]
        for iteration in range(80):
            z=x@w+b[ids]
            p=np.exp(-np.logaddexp(0,-z))
            err=p-y; v=p*(1-p)
            gw=x.T@err+penalty*w
            gb=np.bincount(ids,weights=err,minlength=len(b))+b
            if max(abs(gw).max(),abs(gb).max())<1e-5: break
            h=1+np.bincount(ids,weights=v,minlength=len(b))
            cross=np.stack([np.bincount(ids,weights=v*a,minlength=len(b)) for a in x.T])
            dw=np.linalg.solve(x.T@(v[:,None]*x)+np.diag(penalty)-(cross/h)@cross.T,
                               gw-cross@(gb/h))
            db=(gb-cross.T@dw)/h
            # Ограничение размера шага в логитах предотвращает расходимость.
            step=min(1,3/max(1,np.abs(x@dw+db[ids]).max()))
            w-=step*dw;b-=step*db
        else: raise RuntimeError("Нет сходимости")
        d.loc[test,name]=np.exp(-np.logaddexp(0,-(design(d.loc[test])@w+b[held])))
assert np.isfinite(d[["base","hints"]]).all().all()


def compare(g):
    y=g.correct.to_numpy()
    losses=[]
    for name in ["base","hints"]:
        p=g[name].to_numpy().clip(1e-12,1-1e-12)
        loss=-np.where(y,np.log(p),np.log1p(-p))
        losses.append(loss)
        print(name,"log loss",round(loss.mean(),6),"Brier",round(((p-y)**2).mean(),6))
    diff=losses[1]-losses[0]
    a=pd.Series(diff).groupby(g.user_id.to_numpy()).agg(["sum","size"]).to_numpy()
    rng=np.random.default_rng(42)
    draws=[a[rng.integers(len(a),size=len(a))].sum(axis=0) for _ in range(2000)]
    sums,counts=np.array(draws).T
    print("Попытки, студенты, разница и 95%-й интервал:",len(g),len(a),diff.mean(),np.quantile(sums/counts,[.025,.975]))
compare(d)
compare(d[d.n>=20])
d[["user_id","order_id","problem_id","correct","n","fold","base","hints"]].to_csv("assistments_predictions.csv.gz",index=False)
