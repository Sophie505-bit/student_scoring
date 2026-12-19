from pathlib import Path
import hashlib, zipfile
import numpy as np
import pandas as pd
archive=Path("mooccubex_cohort.zip")
if not archive.exists():
    from google.colab import files
    archive=next(Path(k) for k in files.upload() if k.endswith(".zip"))
with zipfile.ZipFile(archive) as z:
    data=pd.read_csv(z.open("first_attempts.csv"))
def bucket(user):
    return int.from_bytes(hashlib.sha256(("baseline-v1/"+user).encode()).digest()[:8],"big")%5
test=data.user_id.map(bucket).eq(0).to_numpy()
train=~test
assert set(data.user_id[train]).isdisjoint(data.user_id[test])
assert not data.duplicated(["user_id","task_id"]).any()
print(data.assign(split=np.where(test,"test","train")).groupby("split").agg(
    студенты=("user_id","nunique"),попытки=("target","size"),верные=("target","sum"),
    курсы=("course_id","nunique")))

labels=data.target.to_numpy(float)
cats=[]
for col in ["course_id","task_id"]:
    vocab=pd.Index(data.loc[train,col].unique())
    cats.append(vocab.get_indexer(data[col])+1)
def sigmoid(x):
    return np.exp(-np.logaddexp(0,-x))
def fit(use_video):
    fields=["prior_answers","same_course_answers"]
    if use_video: fields+=["prior_video_segments","same_course_segments"]
    x=np.log1p(data[fields].to_numpy(float))
    if use_video: x=np.column_stack([x,(x[:,-2:]>0).astype(float)])
    x=(x-x[train].mean(0))/np.maximum(x[train].std(0),1e-8)
    x=np.column_stack([np.ones(len(x)),x])
    X=x[train]; y=labels[train]; groups=[c[train] for c in cats]
    beta=np.zeros(X.shape[1]); penalty=np.ones(len(beta)); penalty[0]=0
    weights=[np.zeros(c.max()+1) for c in cats]
    eta=np.zeros(len(y))
    # Joint Newton step via conjugate gradients and implicit sparse design matrix.
    sizes=[len(beta)]+[len(w) for w in weights]
    cuts=np.cumsum(sizes)[:-1]
    def forward(w):
        b,c,q=np.split(w,cuts)
        return X@b+c[groups[0]]+q[groups[1]]
    def transpose(v):
        return np.concatenate([X.T@v]+[np.bincount(g,weights=v,minlength=n) for g,n in zip(groups,sizes[1:])])
    w=np.zeros(sum(sizes)); reg=np.ones(len(w));reg[0]=0
    def objective(w,eta):
        return np.logaddexp(0,(1-2*y)*eta).sum()+0.5*np.dot(reg*w,w)
    for iteration in range(40):
        prob=sigmoid(eta); var=prob*(1-prob)
        grad=transpose(prob-y)+reg*w
        if np.max(np.abs(grad))<0.002: break
        diag=reg+np.concatenate([(X**2).T@var]+[np.bincount(g,weights=var,minlength=n) for g,n in zip(groups,sizes[1:])])
        step=np.zeros_like(w); residual=-grad; d=residual/diag; rz=np.dot(residual,d)
        for _ in range(250):
            Hd=transpose(var*forward(d))+reg*d
            rate=rz/np.dot(d,Hd);step+=rate*d; residual=residual-rate*Hd
            if abs(residual).max()<0.0002: break
            new=np.dot(residual,residual/diag);d=residual/diag+(new/rz)*d;rz=new
        shift=forward(step); rate=1
        old=objective(w,eta)
        while objective(w+rate*step,eta+rate*shift)>old and rate>1e-7: rate*=0.5
        w+=rate*step;eta+=rate*shift
    else: raise RuntimeError("Оптимизация не сошлась")
    b,c,q=np.split(w,cuts)
    print("С видео" if use_video else "По отправкам","· итерации:",iteration,"· максимум градиента:",round(abs(grad).max(),6))
    return sigmoid(x[test]@b+c[cats[0][test]]+q[cats[1][test]])
pred=data.loc[test,["user_id","task_id","course_id","time_us","target","prior_video_segments","both20"]].copy()
pred["answers"]=fit(False)
pred["video"]=fit(True)

def losses(y,p):
    p=np.clip(p,1e-15,1-1e-15)
    return -y*np.log(p)-(1-y)*np.log1p(-p)
def scores(g,col):
    y=g.target.to_numpy();p=g[col].to_numpy();n1=y.sum();n0=len(y)-n1
    ranks=pd.Series(p).rank().to_numpy()
    return np.array([losses(y,p).mean(),((p-y)**2).mean(),
                     (ranks[y==1].sum()-n1*(n1+1)/2)/(n1*n0)])
rows=[]
for name,g in [("Все",pred),("Есть прошлое видео",pred[pred.prior_video_segments>0]),
               ("Оба типа и ≥20",pred[pred.both20])]:
    a=scores(g,"answers");v=scores(g,"video")
    for metric,base,ext in zip(["Log loss","Brier","ROC-AUC"],a,v):
        rows.append([name,len(g),g.user_id.nunique(),metric,base,ext,ext-base])
results=pd.DataFrame(rows,columns=["Выборка","Ответы","Студенты","Метрика","Отправки","С видео","Δ"])
print(results.to_string(index=False,float_format=lambda x:f"{x:.6f}"))
delta=losses(pred.target,pred.video)-losses(pred.target,pred.answers)
per_user=delta.groupby(pred.user_id).agg(["sum","size"]).to_numpy()
rng=np.random.default_rng(42)
totals=per_user[rng.integers(len(per_user),size=(3000,len(per_user)))].sum(1)
ci=np.quantile(totals[:,0]/totals[:,1],[.025,.975])
print("95% интервал Δ log loss:",ci)