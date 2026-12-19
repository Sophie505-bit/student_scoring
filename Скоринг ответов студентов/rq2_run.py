import contextlib, io, json, os, re, sys, shutil
from pathlib import Path

root = Path(__file__).resolve().parent
os.chdir(root)
project = root.parent
sys.dont_write_bytecode = True
sys.path.insert(0,str(project/'work/per_deps'))
base = json.loads((project/'outputs/perseus_fixed_answers.ipynb').read_text(encoding='utf8'))
source = [''.join(c['source']) for c in base['cells']]
archive = 'mooccubex_cohort.zip'
if not Path(archive).exists():
    shutil.copyfile(project/'outputs'/archive,archive)
cells = []
state = {}
def cell(code, local=None):
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        exec(local or code,state)
    cells.append(dict(cell_type='code',metadata={},source=code.splitlines(True),execution_count=len(cells),outputs=[dict(output_type='stream',name='stdout',text=log.getvalue().splitlines(True))]))
    print(log.getvalue()[-4000:],flush=True)

def md(text):
    cells.append(dict(cell_type='markdown',metadata={},source=text.splitlines(True)))

def save():
    Path('04_course_expansion.ipynb').write_text(json.dumps(dict(nbformat=4,nbformat_minor=4,metadata=base['metadata'],cells=cells),ensure_ascii=False),encoding='utf8')

md('# Улучшает ли добавление курсов скоринг?\nMOOCCubeX. Один общий тест по студентам. Для каждого курса сравниваем отдельную модель со случаем, когда к её обучающим ответам добавлены ответы остальных 11 курсов. Во всех вариантах сохраняем историю самого студента, включая доступные до прогноза действия в других курсах. Это проверка расширения обучающей выборки, а не ограничения личной истории одним курсом. Тест ретроспективный, по новым студентам знакомых курсов. Для повторения загрузите mooccubex_cohort.zip. Меньший log loss и Brier лучше.')
module_dir = next((project/'work/per').glob('*/perseus/core/backbone/history/bert.py')).parent
cell(source[1],re.sub(r'    return urllib.request.urlopen[^\n]+',lambda _:f"    return (Path({str(module_dir)!r})/(name+'.py')).read_bytes()",source[1]))
cell(source[2])
cell(source[3])
cell("""S,K,counts,Y=tensors(False)
video=video_context(); plain=torch.zeros_like(video); plain[:,:2]=counts[:,:2]
people=np.random.default_rng(42).permutation(sorted(data.user_id.unique()))
test=data.user_id.isin(people[::4]).to_numpy()
assert set(data.user_id[test]).isdisjoint(data.user_id[~test])
courses=sorted(data.course_id.unique())
print(pd.crosstab(data.course_id,test).rename(columns={False:'train',True:'test'}))
print('Students train/test:',data.user_id[~test].nunique(),data.user_id[test].nunique())
""")
md('Логистическая регрессия получает счётчики истории, сводку последних отправок, идентификаторы задания и курса. Видео добавляет те же сводные признаки, что и у сети. Коэффициенты задания и курса регуляризованы. Сеть использует агрегатор Perseus по последним 20 отправкам. Обе версии сети обучаются три эпохи с двумя инициализациями, затем вероятности усредняются. Число проходов по данным одинаково; расширенная модель получает больше обновлений.')
cell("""def fit_logistic(ix,jx,C,Q,D):
    # Penalized logistic regression with sparse item and course intercepts.
    ok=K.numpy()!=0
    seq=S.numpy()
    means=(seq[:,:,[0,1,4]]*ok[:,:,None]).sum(1)/np.maximum(1,ok.sum(1))[:,None]
    X=np.column_stack([np.ones(len(data)),C.numpy(),means])
    a,b=X[ix],X[jx]
    q,d=Q[ix].numpy(),D[ix].numpy()
    intercepts=[np.zeros(int(q.max())+1),np.zeros(int(d.max())+1)]
    beta=np.zeros(a.shape[1]); y=Y[ix].numpy()
    penalty=np.eye(len(beta)); penalty[0,0]=1e-6
    for iteration in range(65):
        eta=a@beta+intercepts[0][q]+intercepts[1][d]
        prob=1/(1+np.exp(-eta.clip(-35,35)))
        err=prob-y; weights=prob*(1-prob)
        beta-=np.linalg.solve((a.T*weights)@a+penalty,a.T@err+penalty@beta).clip(-1,1)
        for ids,coef in zip((q,d),intercepts):
            eta=a@beta+intercepts[0][q]+intercepts[1][d]
            prob=1/(1+np.exp(-eta.clip(-35,35)))
            grad=np.bincount(ids,weights=prob-y,minlength=len(coef))+4*coef
            curvature=np.bincount(ids,weights=prob*(1-prob),minlength=len(coef))+4
            coef-=(grad/curvature).clip(-1,1)
    eta=b@beta+intercepts[0][Q[jx].numpy()]+intercepts[1][D[jx].numpy()]
    return 1/(1+np.exp(-eta.clip(-35,35)))

def fit_net(ix,jx,C,Q,D,seed):
    torch.manual_seed(seed)
    model=Scorer(int(Q[ix].max()),int(D[ix].max())).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002)
    def logits(indices):
        return model(*[x[indices].to(device) for x in (S,K,C,Q,D)])
    for epoch in range(3):
        perm=np.random.default_rng(seed+epoch).permutation(ix)
        for batch in np.array_split(perm,max(1,int(np.ceil(len(perm)/512)))):
            optimizer.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(logits(batch),Y[batch].to(device)).backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return np.concatenate([logits(j).sigmoid().cpu().numpy() for j in np.array_split(jx,max(1,int(np.ceil(len(jx)/512))))])

pred=data.loc[test,['user_id','task_id','course_id','time_us','target']].copy()
for course in [None]+courses:
    scope='pooled' if course is None else 'single'
    keep=np.ones(len(data),bool) if course is None else data.course_id.eq(course).to_numpy()
    ix=np.flatnonzero(~test & keep); jx=np.flatnonzero(test & keep)
    def ids(name):
        vocab=pd.Index(data.iloc[ix][name].unique())
        return torch.from_numpy(vocab.get_indexer(data[name])+1)
    Q,D=ids('task_id'),ids('course_id')
    for label,C in [('answers',plain),('video',video)]:
        pred.loc[jx,f'{scope}_{label}_logistic']=fit_logistic(ix,jx,C,Q,D)
        for seed in [42,43]:
            pred.loc[jx,f'{scope}_{label}_net_{seed}']=fit_net(ix,jx,C,Q,D,seed)
        pred.loc[jx,f'{scope}_{label}_net']=pred.loc[jx,[f'{scope}_{label}_net_{s}' for s in [42,43]]].mean(axis=1)
    print(scope,course,len(ix),len(jx))
assert pred.notna().all().all()
pred.to_csv('rq2_predictions.csv.gz',index=False)
""")
cell("""y=pred.target.to_numpy()
def loss(c):
    p=pred[c].to_numpy().clip(1e-7,1-1e-7)
    return -np.where(y,np.log(p),np.log1p(-p))
cols=[c for c in pred if c.endswith(('_logistic','_net'))]
scores=pd.DataFrame([[c,loss(c).mean(),np.mean((pred[c]-y)**2)] for c in cols],columns=['model','logloss','brier'])
scores.to_csv('rq2_scores.csv',index=False)
print(scores.sort_values('logloss').round(6).to_string(index=False))
by=pd.DataFrame({c:loss(c) for c in cols}).groupby(pred.course_id.to_numpy()).mean()
by.to_csv('rq2_courses.csv'); print(by.round(4).to_string())
def contrast(a,b):
    delta=loss(a)-loss(b)
    groups=pd.Series(delta).groupby(pred.user_id.to_numpy()).agg(['sum','size']).to_numpy()
    boot=np.random.default_rng(42).integers(len(groups),size=(2000,len(groups)))
    totals,n=groups[boot].sum(axis=1).T
    return [a,b,delta.mean(),*np.quantile(totals/n,[.025,.975]),int((by[a]<by[b]).sum())]
pairs=[('pooled_'+v+'_'+m,'single_'+v+'_'+m) for v in ['answers','video'] for m in ['net','logistic']]
pairs+=[(s+'_'+v+'_net',s+'_'+v+'_logistic') for s in ['single','pooled'] for v in ['answers','video']]
pairs+=[(s+'_video_'+m,s+'_answers_'+m) for s in ['single','pooled'] for m in ['net','logistic']]
diff=pd.DataFrame([contrast(a,b) for a,b in pairs],columns=['A','B','delta','low95','high95','courses_A_better'])
diff.to_csv('rq2_differences.csv',index=False)
print(diff.round(6).to_string(index=False))
print('Повторные инициализации:',{c:round(loss(c).mean(),6) for c in pred if c.endswith(('_42','_43'))})
""")
save()
