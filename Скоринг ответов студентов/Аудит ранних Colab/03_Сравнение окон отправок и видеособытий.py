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
for name in ["mooccubex_cohort.zip"]:
    if not Path(name).exists():
        from google.colab import files
        files.upload()
z=zipfile.ZipFile("mooccubex_cohort.zip")
with z.open("first_attempts.csv") as f: data=pd.read_csv(f)


L=20
def tensors(include_video):
    seq=np.zeros((len(data),L,5),np.float32)
    kind=np.zeros((len(data),L),np.int64)
    groups=data.groupby("user_id").indices
    with z.open("user_histories.jsonl") as stream:
        for line in stream:
            rec=json.loads(line);rows=groups.get(rec["user_id"])
            if rows is None: continue
            ev=rec["events"] if include_video else [e for e in rec["events"] if e["type"]=="submit"]
            ticks=np.array([round(datetime.fromisoformat(e["time_utc"]).timestamp()*1e6) for e in ev],dtype=np.int64)
            typ=np.array([1 if e["type"]=="submit" else 2 for e in ev])
            course=np.array([e["course_id"] for e in ev],dtype=object)
            def val(e,k):
                x=e["features"].get(k)
                return float(x) if x is not None and np.isfinite(x) else 0.
            speed=np.array([val(e,"speed") for e in ev])
            pos=np.array([val(e,"start_point") for e in ev])
            sub=data.iloc[rows];cut=sub.time_us.to_numpy()
            end=np.searchsorted(ticks,cut)
            assert np.array_equal(end,sub.prior_events if include_video else sub.prior_answers)
            ix=end[:,None]-L+np.arange(L)
            ok=ix>=0;ix=np.maximum(ix,0)
            kind[rows]=np.where(ok,typ[ix],0)
            seq[rows,:,0]=np.log1p(np.maximum(cut[:,None]-ticks[ix],0)/1e6)/16
            seq[rows,:,1]=course[ix]==sub.course_id.to_numpy()[:,None]
            seq[rows,:,2]=np.clip(speed[ix],0,8)/4
            seq[rows,:,3]=np.log1p(np.maximum(pos[ix],0))/8
            seq[rows,:,4]=course[ix]!=None
    seq[kind==0]=0
    counts=np.log1p(data[["prior_answers","same_course_answers","prior_video_segments","same_course_segments"]].to_numpy(np.float32))/6
    if not include_video: counts[:,2:]=0
    return tuple(map(torch.from_numpy,(seq,kind,counts,data.target.to_numpy(np.float32))))

class Scorer(nn.Module):
    def __init__(self,nq,nc):
        super().__init__()
        self.submit=nn.Linear(3,16)
        self.video=nn.Linear(5,16)
        self.ctx=nn.Linear(4,16)
        self.q=nn.Embedding(nq+1,16,padding_idx=0)
        self.c=nn.Embedding(nc+1,16,padding_idx=0)
        self.hist=Encoder(16,L+1,num_heads=1,num_layers=1,dropout=0.1)
        self.head=nn.Linear(16,1)
    def forward(self,s,k,c,q,course):
        x=torch.where((k==1).unsqueeze(-1),self.submit(s[:,:,[0,1,4]]),self.video(s))
        context=self.ctx(c)+self.q(q)+self.c(course)
        x=torch.cat([x,context[:,None,:]],1)
        valid=torch.cat([k!=0,torch.ones_like(q[:,None],dtype=torch.bool)],1)
        positions=valid.long().cumsum(1)*valid
        mask=(~valid[:,None,:]).expand(-1,L+1,-1)
        h=self.hist(x,positions,positions,mask)
        return self.head(h[:,-1]).squeeze(-1)

def experiment(seed, S,K,C,Y):
    result=np.full(len(data),np.nan)
    for course_id in sorted(data.course_id.unique()):
        test=data.course_id.eq(course_id)
        train=~test & ~data.user_id.isin(data.loc[test,"user_id"])
        assert set(data.loc[train,"task_id"]).isdisjoint(data.loc[test,"task_id"])
        def ids_for(col):
            vocab=pd.Index(data.loc[train,col].unique())
            return torch.from_numpy(vocab.get_indexer(data[col])+1),len(vocab)
        Q,nq=ids_for("task_id");D,nc=ids_for("course_id")
        torch.manual_seed(seed)
        model=Scorer(nq,nc).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=.002)
        def batch(ix,training):
            s,k,c,q,d=[x[ix].to(device) for x in [S,K,C,Q,D]]
            if training:
                hidden=torch.rand(len(ix),device=device)<.3
                q=q.masked_fill(hidden,0);d=d.masked_fill(hidden,0)
            return model(s,k,c,q,d)
        perm=np.random.default_rng(42).permutation(np.flatnonzero(train))
        for start in range(0,len(perm),512):
            ix=perm[start:start+512]
            opt.zero_grad()
            loss=nn.functional.binary_cross_entropy_with_logits(batch(ix,True),Y[ix].to(device))
            loss.backward();opt.step()
        model.eval()
        with torch.no_grad():
            indices=np.flatnonzero(test)
            for start in range(0,len(indices),512):
                ix=indices[start:start+512]
                result[ix]=batch(ix,False).sigmoid().cpu().numpy()
        print(course_id,int(test.sum()),flush=True)
    assert np.isfinite(result).all()
    return result

for mode,include in [("answers_only",False),("with_video",True)]:
    inputs=tensors(include)
    for seed in [42,43,44]:
        column=f"{mode}_{seed}"
        data[column]=experiment(seed,*inputs)
    del inputs

def scores(g,col):
    y=g.target.to_numpy();p=np.clip(g[col].to_numpy(float),1e-7,1-1e-7)
    n=y.sum();m=len(y)-n
    return {"logloss":float(-np.where(y,np.log(p),np.log1p(-p)).mean()),
            "brier":float(((p-y)**2).mean()),"auc":(pd.Series(p).rank().to_numpy()[y==1].sum()-n*(n+1)/2)/(n*m) if n*m else np.nan}
rows=[]
for group,g in [("all",data),("both20",data[data.both20]),*data.groupby("course_id")]:
    for seed in [42,43,44]:
        a=scores(g,f"answers_only_{seed}");v=scores(g,f"with_video_{seed}")
        rows.append(dict(group=group,seed=seed,n=len(g),students=g.user_id.nunique(),
                         **{"answers_"+k:t for k,t in a.items()},**{"video_"+k:t for k,t in v.items()},
                         delta_logloss=v["logloss"]-a["logloss"]))
results=pd.DataFrame(rows)
print(results[results.group.isin(["all","both20"])].round(6).to_string(index=False))
print("Разница log loss по курсам, усреднена по трём запускам:")
print(results[~results.group.isin(["all","both20"])].groupby("group").delta_logloss.mean().round(5))
