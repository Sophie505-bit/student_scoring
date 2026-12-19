import contextlib, io, json, os, re, sys, textwrap
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
os.chdir(root)
sys.dont_write_bytecode=True
sys.path.insert(0,str(root.parent/'work/per_deps'))
old=json.loads(Path('04_course_expansion.ipynb').read_text(encoding='utf8'))
parts=[''.join(c['source']) for c in old['cells']]
nb=dict(nbformat=4,nbformat_minor=4,metadata=old['metadata'],cells=[])
state={}
def md(text):
    nb['cells'].append(dict(cell_type='markdown',metadata={},source=text.splitlines(True)))
def run(code,local=None):
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(local or code,state)
    nb['cells'].append(dict(cell_type='code',metadata={},execution_count=len(nb['cells']),source=code.splitlines(True),outputs=[dict(output_type='stream',name='stdout',text=buf.getvalue().splitlines(True))]))
    print(buf.getvalue()[-4500:],flush=True)

md('# Кривая обучения на MOOCCubeX\nМеняем число обучающих студентов, сохраняя все 12 курсов, архитектуру и 500 обновлений Perseus. Сравниваем с лучшим бейзлайном предыдущего этапа — регрессией по сложности задания и числу прошлых отправок, обучаемой отдельно для каждого курса. История сети содержит до 20 прошлых отправок. Требуется mooccubex_cohort.zip. Для каждого из двух разбиений тест постоянен, обучающие наборы вложены. Тестовые студенты из двух разбиений могут пересекаться. Видеосводка исключена по итогам предыдущего эксперимента.')
mods=next((root.parent/'work/per').glob('*/perseus/core/backbone/history/bert.py')).parent
run(parts[1],re.sub(r'    return urllib.request.urlopen[^\n]+',lambda _:f"    return (Path({str(mods)!r})/(name+'.py')).read_bytes()",parts[1]))
run(parts[2].split('def video_context')[0])
run(parts[3])
ref=next(s for s in parts if 'def reference_models' in s)
ref=ref[:ref.index('        # A histogram') if '        # A histogram' in ref else ref.index('    # A histogram')]
ref += '    return 1/(1+np.exp(-T@beta))\n'
run(ref)
run("""S,K,counts,Y=tensors(False)
C=torch.zeros((len(data),10));C[:,:2]=counts[:,:2]
Qdata=data.rename(columns={'user_id':'student','task_id':'item','prior_answers':'prior_count'})
def score(ix,jx):
    def vocab(name):
        index=pd.Index(data.iloc[ix][name].unique())
        return torch.from_numpy(index.get_indexer(data[name])+1),len(index)
    Q,nq=vocab('task_id');D,nc=vocab('course_id')
    torch.manual_seed(42)
    model=Scorer(nq,nc).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002)
    def logits(indices):
        return model(*[x[indices].to(device) for x in (S,K,C,Q,D)])
    rng=np.random.default_rng(42)
    steps=0
    while steps<500:
        shuffled=rng.permutation(ix)
        for start in range(0,len(ix),512):
            batch=shuffled[start:start+512]
            if len(batch)<512: continue
            optimizer.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(logits(batch),Y[batch].to(device)).backward()
            optimizer.step();steps+=1
            if steps==500: break
    model.eval()
    with torch.no_grad():
        return np.concatenate([logits(j).sigmoid().cpu().numpy() for j in np.array_split(jx,int(np.ceil(len(jx)/512)))])

records=[]
for split in [42,73]:
    users=np.random.default_rng(split).permutation(sorted(data.user_id.unique()))
    test_ids=users[::4]
    candidates=np.random.default_rng(split+1).permutation(users[np.arange(len(users))%4!=0])
    jx=np.flatnonzero(data.user_id.isin(test_ids))
    for frac in [.25,.5,1.]:
        train_ids=candidates[:int(len(candidates)*frac)]
        ix=np.flatnonzero(data.user_id.isin(train_ids))
        assert not set(train_ids)&set(test_ids)
        assert data.iloc[ix].course_id.nunique()==12
        out=data.iloc[jx][['user_id','task_id','course_id','time_us','target']].copy()
        out['net']=score(ix,jx)
        for course,b in Qdata.iloc[jx].groupby('course_id'):
            train=Qdata.iloc[ix];train=train[train.course_id==course]
            out.loc[b.index,'logistic']=reference_models(train,b)
        assert np.isfinite(out[['net','logistic']]).all().all()
        records.append(out.assign(split=split,fraction=frac,n_train=len(ix),students_train=len(train_ids)))
result=pd.concat(records,ignore_index=True)
result.to_csv('curve_predictions.csv.gz',index=False)
""")
run("""def losses(g,m):
    p=g[m].to_numpy(dtype=float).clip(1e-7,1-1e-7)
    return -np.where(g.target,np.log(p),np.log1p(-p))
def interval(d,g):
    units=pd.Series(d).groupby(g.user_id.to_numpy()).agg(['sum','size']).to_numpy()
    draws=np.random.default_rng(42).integers(len(units),size=(2000,len(units)))
    sums,n=units[draws].sum(axis=1).T
    return np.quantile(sums/n,[.025,.975])
rows=[]
for (split,frac),g in result.groupby(['split','fraction']):
    net=losses(g,'net');lr=losses(g,'logistic');dif=net-lr
    rows.append([split,frac,g.students_train.iloc[0],g.n_train.iloc[0],len(g),net.mean(),lr.mean(),dif.mean(),*interval(dif,g)])
summary=pd.DataFrame(rows,columns=['split','fraction','students_train','attempts_train','test','Perseus','logistic','gap','low95','high95'])
print(summary.round(6).to_string(index=False))
summary.to_csv('curve_metrics.csv',index=False)
for split,g in result.groupby('split'):
    small=g[g.fraction==.25];large=g[g.fraction==1.]
    keys=['user_id','course_id','task_id','time_us','target']
    assert small[keys].reset_index(drop=True).equals(large[keys].reset_index(drop=True))
    delta=losses(large,'net')-losses(small,'net')
    print(split,'Изменение log loss Perseus 100% минус 25%:',delta.mean(),interval(delta,large))
""")
s=state['summary']
md('## Вывод\nПри переходе с 25% на 100% обучающих студентов разница log loss «Perseus минус регрессия» изменилась следующим образом. '+' '.join(f'Разбиение {k}: {g.gap.iloc[0]:+.5f} → {g.gap.iloc[-1]:+.5f}.' for k,g in s.groupby('split'))+' Отрицательное значение означает преимущество сети. Проверка относится к новым студентам 12 знакомых курсов, одной инициализации и 500 шагам сети на каждом объёме. Более крупные объёмы требуют новых данных.')
Path('05_learning_curve.ipynb').write_text(json.dumps(nb,ensure_ascii=False),encoding='utf8')
