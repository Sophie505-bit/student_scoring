import os,sys,json,zipfile,contextlib,io,re,shutil
from pathlib import Path
import numpy as np,pandas as pd
folder=Path(__file__).resolve().parent
os.chdir(folder)
out=folder.parent/'outputs';w=folder.parent/'work'
sys.dont_write_bytecode=True
def run(nb,filename,patch=None):
    g={}
    for i,c in enumerate(nb['cells']):
        if c['cell_type']=='code':
            body=''.join(c['source']);b=io.StringIO()
            if patch:body=patch(body)
            with contextlib.redirect_stdout(b):exec(body,g)
            c.update(execution_count=i,outputs=[dict(output_type='stream',name='stdout',text=b.getvalue().splitlines(True))]);print(i,b.getvalue()[:1800],flush=True)
    (folder/filename).write_text(json.dumps(nb,ensure_ascii=False),encoding='utf8')
if sys.argv[1]=='ed':
    sys.path.insert(0,str(w/'per_deps'))
    nb=json.loads((out/'ednet_regions.ipynb').read_text(encoding='utf8'))
    c=nb['cells'];c[0]['source']=['# Устойчивость EdNet-KT4\nТри неизменных разбиения по студентам и три инициализации 42, 43 и 44. Во всех сравнениях используем одинаковые вопросы и целевые ответы. Отрицательная разница log loss относительно отправок означает улучшение.']
    c[3]['source']=''.join(c[3]['source']).replace('for seed in [42]:','for seed in [42,43,44]:').splitlines(True)
    c[4]['source']=("""def loss(col):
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
""").splitlines(True)
    shutil.copyfile(out/'ednet_regions.zip',folder/'ednet_regions.zip')
    p=next((w/'per').glob('*/perseus/core/backbone/history/bert.py')).parent
    run(nb,'02_ednet_stability.ipynb',lambda s:re.sub('    return urllib.request.urlopen[^\n]+',lambda _:f"    return (Path({str(p)!r})/(name+'.py')).read_bytes()",s))
else:
    m=pd.read_csv(out/'perseus_ablation_predictions.csv.gz')
    m['p']=m[[f'answers_only_{s}' for s in (42,43,44)]].mean(axis=1)
    m[['course_id','user_id','time_us','target','p']].to_csv('course_time_inputs.csv.gz',index=False)
    nb=json.loads((out/'course_recalibration.ipynb').read_text(encoding='utf8'))
    nb['cells'][0]['source']=['# Поправка по ранним ответам на новом курсе\nЗамороженные прогнозы при исключении курса и его студентов из обучения. В режиме temporal тест состоит из студентов, впервые наблюдавшихся после отсечки; все их тестовые ответы строго позже калибровочных. Общий тест для бюджетов 0/25/100/500 фиксируется после первых 500 записей калибровочной группы. Результаты условны на готовой базовой модели и предполагают доступность меток к отсечке. Фактическое время выставления оценок неизвестно. В режиме random повторяем исходную проверку без календарного ограничения. Десять разбиений по студентам, одинаковый вес каждой попытки внутри запуска.']
    nb['cells'][1]['source']=("""import pandas as pd,numpy as np
from pathlib import Path
if not Path('course_time_inputs.csv.gz').exists():
    from google.colab import files
    files.upload()
data=pd.read_csv('course_time_inputs.csv.gz')
def logits(p):
    p=np.clip(p,1e-7,1-1e-7)
    return np.log(p/(1-p))
def scores(y,p):
    bins=np.minimum((10*p).astype(int),9)
    return [-np.where(y,np.log(p),np.log1p(-p)).mean(),np.mean((p-y)**2),sum(abs((p-y)[bins==i].sum()) for i in range(10))/len(y)]
rows=[]
for seed in range(10):
    for course,g in data.groupby('course_id'):
        ids=np.random.default_rng(seed).permutation(sorted(g.user_id.unique()))
        cal=g[g.user_id.isin(ids[::2])].sort_values(['time_us','user_id'],kind='stable')
        other=g[g.user_id.isin(ids[1::2])]
        cutoff=cal.time_us.iloc[499]
        for mode in ['temporal','random']:
            train=cal if mode=='temporal' else cal.sample(frac=1,random_state=seed)
            test=other[other.groupby('user_id').time_us.transform('min')>cutoff] if mode=='temporal' else other
            if len(test)==0: continue
            assert set(train.user_id).isdisjoint(test.user_id)
            if mode=='temporal': assert train.iloc[:500].time_us.max()<test.time_us.min()
            for k in [0,25,100,500]:
                t=train.iloc[:k];z=logits(t.p.to_numpy());b=0.
                for _ in range(30):
                    p=1/(1+np.exp(-(z+b)))
                    step=((p-t.target).sum()+b)/(1+(p*(1-p)).sum())
                    b-=np.clip(step,-1,1)
                    if abs(step)<1e-9:break
                p=1/(1+np.exp(-(logits(test.p.to_numpy())+b)))
                rows.append([seed,course,mode,k,len(test),test.user_id.nunique(),*scores(test.target.to_numpy(),p)])
r=pd.DataFrame(rows,columns=['seed','course','mode','k','n','students','logloss','brier','ECE'])
r.to_csv('course_time_results.csv',index=False)
summary=[]
for (mode,k,seed),g in r.groupby(['mode','k','seed']):
    summary.append([mode,k,seed,len(g),g.n.sum(),*np.average(g[['logloss','brier','ECE']],weights=g.n,axis=0)])
s=pd.DataFrame(summary,columns=['mode','k','seed','courses','n','logloss','brier','ECE'])
print(s.groupby(['mode','k'])[['courses','n','logloss','brier','ECE']].mean().round(5))
wide=s.pivot(index=['mode','seed'],columns='k',values='logloss')
print('Число повторов с улучшением при 500 метках:',(wide[500]<wide[0]).groupby(level=0).sum())
""").splitlines(True)
    run(nb,'01_course_time.ipynb')
