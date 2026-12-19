import hashlib, io, json, sys, types, urllib.request, zipfile
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from torch import nn
torch.set_num_threads(3)
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
rev="abcb36873ea791fa7e15c63cb8ac3036ed7fb401"
def source(name):
    return urllib.request.urlopen(f"https://raw.githubusercontent.com/perseus2026/perseus/{rev}/perseus/core/backbone/history/{name}.py").read()
# Изолируем два неизменённых модуля upstream от необязательных компонентов CLI.
def load_encoder():
    import builtins
    base=types.ModuleType("base")
    exec(source("base"),base.__dict__)
    def imports(name,*args,**kwargs):
        if name=="perseus.core.backbone.history": return types.SimpleNamespace(base=base)
        return builtins.__import__(name,*args,**kwargs)
    mod={"__name__":"perseus_bert","__builtins__":dict(vars(builtins),__import__=imports)}
    exec(source("bert"),mod)
    return mod["Aggregator"]
Encoder=load_encoder()

if not Path("ednet_regions.zip").exists():
    from google.colab import files
    files.upload()
z=zipfile.ZipFile("ednet_regions.zip")
qs=pd.read_csv(z.open("questions.csv")).set_index("question_id")
keys=qs.to_dict("index")


rows=[]; histories=[]; inputs=[[],[]]
for file in sorted(n for n in z.namelist() if n.startswith("u")):
    df=pd.read_csv(z.open(file)).sort_values("timestamp",kind="stable")
    timestamps=df.timestamp.to_numpy()
    # Токен показывает действие и тип объекта: вопрос, блок или учебный материал.
    tokens=(df.action_type+":"+df.item_id.fillna("").astype(str).str[:1]).to_numpy()
    submit_ix=np.flatnonzero(df.action_type.eq("submit"))
    audio=np.r_[0,np.cumsum(tokens=="play_audio:b")]; lecture=np.r_[0,np.cumsum(tokens=="enter:l")]; seen=set(); active=None; graded=[]
    for i,r in enumerate(df.itertuples(index=False)):
        item=str(r.item_id)
        if r.action_type=="enter" and item.startswith("b"):
            active=item; fresh=item not in seen; seen.add(item); pending={}
            start=r.timestamp
            end=np.searchsorted(timestamps,start,side="left")
            windows=[submit_ix[:np.searchsorted(submit_ix,end)][-20:],np.arange(max(0,end-20),end)]
            prior=graded[:-1] if graded and graded[-1][0]>=start else graded
            # При равных метках времени исключаем все совпадающие отправки.
            prev=[(n,c) for t,n,c in prior if t<start]
            count=sum(n for n,c in prev); right=sum(c for n,c in prev)
        elif r.action_type=="respond" and active and item in keys and keys[item]["bundle_id"]==active:
            pending[item]=r.user_answer
        elif r.action_type=="submit" and active==item:
            marks={q:int(a==keys[q]["correct_answer"]) for q,a in pending.items() if a in ("a","b","c","d")}
            if fresh:
                for q,y in marks.items():
                    rows.append((file[:-4],start,q,int(keys[q]["part"]),end,count,right,y,audio[end],lecture[end],np.log1p((start-timestamps[end-1])/1000) if end else 0))
                    for dest,ix in zip(inputs,windows):
                        assert (timestamps[ix]<start).all()
                        dest.append(tokens[ix].tolist())
            graded.append((r.timestamp,len(marks),sum(marks.values())))
            active=None
data=pd.DataFrame(rows,columns=["student","time_ms","question","part","prior_events","count","right","target","audio","lecture","gap"])
assert not data.duplicated(["student","question"]).any()
print("Студенты с целями, попытки, вопросы:",data.student.nunique(),len(data),data.question.nunique())
print(data.head().to_string(index=False))
print("История перед первой строкой с ≥20 действиями:",inputs[1][np.flatnonzero(data.prior_events>=20)[0]])


torch.set_num_threads(2)
x=np.column_stack([np.log1p(data["count"])/6,(data.right+1)/(data["count"]+2),
                   *(data.part==i for i in range(1,8))]).astype("float32")
X=torch.tensor(x); Y=torch.tensor(data.target.to_numpy(),dtype=torch.float32)
class Network(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.context=nn.Linear(X.shape[1],16)
        self.event=nn.Embedding(n+1,16,padding_idx=0)
        self.encoder=Encoder(16,21,num_heads=1,num_layers=1,dropout=.1)
        self.head=nn.Linear(16,1)
    def forward(self,x,k):
        seq=torch.cat([self.event(k),self.context(x)[:,None]],1)
        valid=torch.cat([k!=0,torch.ones_like(k[:,:1],dtype=torch.bool)],1)
        pos=valid.long().cumsum(1)*valid
        h=self.encoder(seq,pos,pos,(~valid[:,None,:]).expand(-1,21,-1))
        return self.head(h[:,-1]).flatten()
users=np.random.default_rng(42).permutation(sorted(data.student.unique()))
data["fold"]=data.student.map({u:i%3 for i,u in enumerate(users)})
for fold in range(3):
    X=torch.tensor(x)
    test=np.flatnonzero(data.fold==fold); train=np.flatnonzero(data.fold!=fold)
    assert set(data.student.iloc[test]).isdisjoint(data.student.iloc[train])
    # Логистическая регрессия по прошлой точности, числу ответов и части TOEIC.
    linear=nn.Linear(X.shape[1],1)
    with torch.no_grad(): linear.weight.zero_();linear.bias.zero_()
    opt=torch.optim.LBFGS(linear.parameters(),max_iter=100,line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss=nn.functional.binary_cross_entropy_with_logits(linear(X[train]).flatten(),Y[train])+linear.weight.square().sum()/(2*len(train))
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad(): data.loc[test,"logistic"]=linear(X[test]).flatten().sigmoid().numpy()
    for mode,windows in zip(["submits","mixed","audio","lecture","gap"],[inputs[0],inputs[1],inputs[0],inputs[0],inputs[0]]):
        extra=np.zeros(len(data),dtype="float32")
        if mode in ["audio","lecture"]: extra=np.log1p(data[mode].to_numpy(dtype="float32"))/6
        if mode=="gap": extra=data.gap.to_numpy(dtype="float32")/10
        X=torch.tensor(np.column_stack([x,extra]))

        vocab={k:i+1 for i,k in enumerate(sorted({k for j in train for k in windows[j]}))}
        # Неизвестный токен имеет отдельный индекс, ноль означает паддинг.
        K=torch.tensor([[0]*(20-len(win))+[vocab.get(k,len(vocab)+1) for k in win] for win in windows])
        for seed in [42,43,44]:
            torch.manual_seed(seed);model=Network(len(vocab)+1)
            opt=torch.optim.AdamW(model.parameters(),lr=.002)
            rng=np.random.default_rng(42)
            for epoch in range(3):
                for batch in np.array_split(rng.permutation(train),int(np.ceil(len(train)/256))):
                    opt.zero_grad()
                    loss=nn.functional.binary_cross_entropy_with_logits(model(X[batch],K[batch]),Y[batch])
                    loss.backward();opt.step()
            model.eval()
            with torch.no_grad():
                for batch in np.array_split(test,int(np.ceil(len(test)/256))):
                    data.loc[batch,f"{mode}_{seed}"]=model(X[batch],K[batch]).sigmoid().numpy()


def loss(col):
    p=data[col].to_numpy().clip(1e-7,1-1e-7)
    assert np.isfinite(p).all()
    return -np.where(data.target,np.log(p),np.log1p(-p))
rows=[]
for mode in ['logistic','submits','mixed','audio','lecture','gap']:
    losses=[];diffs=[]
    for seed in [42,43,44]:
        v=loss('logistic' if mode=='logistic' else f'{mode}_{seed}')
        diff=v-loss(f'submits_{seed}'); losses.append(v.mean());diffs.append(diff)
        for f in range(3):
            mask=data.fold==f
            rows.append([mode,seed,f,v[mask].mean(),diff[mask].mean()])
    delta=np.mean(diffs,axis=0)
    a=pd.Series(delta).groupby(data.student.to_numpy()).agg(['sum','size']).to_numpy()
    ix=np.random.default_rng(42).integers(len(a),size=(2000,len(a)))
    sums,counts=a[ix].sum(axis=1).T
    print(mode, np.round(losses,6),delta.mean(),np.quantile(sums/counts,[.025,.975]))
pd.DataFrame(rows,columns=['model','seed','fold','logloss','delta']).to_csv('ednet_seed_folds.csv',index=False)
