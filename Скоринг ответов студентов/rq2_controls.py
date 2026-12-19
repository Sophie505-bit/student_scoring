import contextlib, io, json, os, sys, textwrap, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

os.chdir(Path(__file__).resolve().parent)
nb = json.loads(Path('03_public_baselines.ipynb').read_text(encoding='utf8'))
old = ''.join(nb['cells'][1]['source'])
code = old[old.index('def difficulty'):old.index('for dataset, g')]
code += 'def reference_models(train,test):\n'
code += textwrap.indent(textwrap.dedent(old[old.index('        p0 ='):old.index('        for model,p')]),'    ')
code += """    return results

reference = data.rename(columns={'user_id':'student','task_id':'item','prior_answers':'prior_count'})
ref_pred = reference.loc[test,['student','item','target']].copy()
for scope,course in [('pooled',None)]+[('single',c) for c in courses]:
    keep=np.ones(len(data),bool) if course is None else data.course_id.eq(course).to_numpy()
    a,b=reference.loc[keep & ~test],reference.loc[keep & test]
    for model,p in reference_models(a,b).items():
        ref_pred.loc[b.index,scope+'_'+model]=p
assert ref_pred.notna().all().all()
ref_rows=[]
for name in ref_pred.columns[3:]:
    p=ref_pred[name].to_numpy().clip(1e-7,1-1e-7)
    target=ref_pred.target.to_numpy()
    ref_rows.append([name,-np.where(target,np.log(p),np.log1p(-p)).mean(),np.mean((p-target)**2)])
ref_scores=pd.DataFrame(ref_rows,columns=['model','logloss','brier'])
print(ref_scores.sort_values('logloss').round(6).to_string(index=False))
ref_scores.to_csv('rq2_reference_scores.csv',index=False)
"""
with zipfile.ZipFile('mooccubex_cohort.zip') as archive:
    data=pd.read_csv(archive.open('first_attempts.csv'))
people=np.random.default_rng(42).permutation(sorted(data.user_id.unique()))
test=data.user_id.isin(people[::4]).to_numpy()
courses=sorted(data.course_id.unique())
buf=io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(code)
print(buf.getvalue())
if '--audit' in sys.argv:
    path=Path('04_course_expansion.ipynb')
    nb=json.loads(path.read_text(encoding='utf8'))
    pred=pd.read_csv('rq2_predictions.csv.gz')
    pred.index=data.index[test]
    audit="""assert np.array_equal(ref_pred.student.to_numpy(),pred.user_id.to_numpy())
assert np.array_equal(ref_pred.item.to_numpy(),pred.task_id.to_numpy())
assert np.array_equal(ref_pred.target.to_numpy(),pred.target.to_numpy())
y_audit=pred.target.to_numpy()
def audited_loss(p):
    p=np.asarray(p,dtype=float).clip(1e-7,1-1e-7)
    return -np.where(y_audit,np.log(p),np.log1p(-p))
gap=audited_loss(pred.pooled_answers_net)-audited_loss(ref_pred.single_logistic)
units=pd.Series(gap).groupby(pred.user_id.to_numpy()).agg(['sum','size']).to_numpy()
draw=np.random.default_rng(42).integers(len(units),size=(2000,len(units)))
total,size=units[draw].sum(axis=1).T
print('Разница с лучшим из пяти бейзлайнов и парный 95% интервал:',gap.mean(),np.quantile(total/size,[.025,.975]))
print('Тренировка / тест:',(~test).sum(),test.sum(),'; студентов с видео в истории:',data.loc[test & data.prior_video_segments.gt(0),'user_id'].nunique())
"""
    out=io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(audit)
    print(out.getvalue())
    nb['cells'].insert(-1,dict(cell_type='code',metadata={},execution_count=1+max(c.get('execution_count',0) or 0 for c in nb['cells']),source=audit.splitlines(True),outputs=[dict(output_type='stream',name='stdout',text=out.getvalue().splitlines(True))]))
    path.write_text(json.dumps(nb,ensure_ascii=False),encoding='utf8')
if '--append' in sys.argv:
    path=Path('04_course_expansion.ipynb')
    nb=json.loads(path.read_text(encoding='utf8'))
    assert not any('def reference_models' in ''.join(c['source']) for c in nb['cells'])
    nb['cells'] += [dict(cell_type='markdown',metadata={},source=['## Контроль по пяти бейзлайнам предыдущего этапа\nПереобучаем их на тех же студентах, что и Perseus. Используем общий неизменный тест.']),dict(cell_type='code',metadata={},execution_count=1+max(c.get('execution_count',0) or 0 for c in nb['cells']),source=code.splitlines(True),outputs=[dict(output_type='stream',name='stdout',text=buf.getvalue().splitlines(True))])]
    scores=pd.read_csv('rq2_scores.csv')
    best=scores.loc[scores.logloss.idxmin()]
    ref=ref_scores.loc[ref_scores.logloss.idxmin()]
    conclusion=f"## Итог на одном разбиении\nСреди восьми основных вариантов наименьший log loss у {best.model}: {best.logloss:.5f}. Среди пяти прежних бейзлайнов в двух режимах лучший — {ref.model}: {ref.logloss:.5f}. Результат относится к новым студентам знакомых курсов. Одновременно изменились число курсов, объём данных и число шагов обучения. Чтобы разделить их вклад, нужны промежуточные размеры выборки и контроль с одинаковым бюджетом."
    nb['cells'].append(dict(cell_type='markdown',metadata={},source=conclusion.splitlines(True)))
    path.write_text(json.dumps(nb,ensure_ascii=False),encoding='utf8')
