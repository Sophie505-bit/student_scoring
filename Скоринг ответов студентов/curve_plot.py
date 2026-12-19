import json
from pathlib import Path
import pandas as pd

root=Path(__file__).resolve().parent
plot="""from reportlab.graphics.shapes import Drawing,String,Line
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics import renderSVG
from reportlab.lib import colors
from IPython.display import SVG,display

drawing=Drawing(660,310)
palette=[colors.HexColor('#245aa8'),colors.HexColor('#ba482c')]
for panel,(split,g) in enumerate(summary.groupby('split')):
    x=55+panel*330
    chart=LinePlot();chart.x=x;chart.y=65;chart.width=245;chart.height=190
    chart.data=[list(zip(g.students_train,g[col])) for col in ['Perseus','logistic']]
    chart.xValueAxis.valueSteps=[422,844,1688]
    chart.xValueAxis.valueMin=400;chart.xValueAxis.valueMax=1710
    chart.yValueAxis.valueMin=float(summary[['Perseus','logistic']].min().min())-.004
    chart.yValueAxis.valueMax=float(summary[['Perseus','logistic']].max().max())+.004
    chart.yValueAxis.labelTextFormat='%.3f'
    for i,colour in enumerate(palette):
        chart.lines[i].strokeColor=colour;chart.lines[i].strokeWidth=2.5
    drawing.add(chart);drawing.add(String(x,275,'Student split '+str(split),fontSize=13))
    drawing.add(String(x+43,36,'Training students',fontSize=11))
for i,label in enumerate(['Perseus','Logistic regression']):
    x=195+i*125
    drawing.add(Line(x,12,x+20,12,strokeColor=palette[i],strokeWidth=2.5))
    drawing.add(String(x+25,8,label,fontSize=10))
drawing.add(String(4,294,'Log loss',fontSize=10))
svg=renderSVG.drawToString(drawing)
display(SVG(svg))
"""
summary=pd.read_csv(root/'curve_metrics.csv')
scope={'summary':summary}
exec(plot.replace('from IPython.display import SVG,display','').replace('display(SVG(svg))',''),scope)
svg=scope['svg']
if isinstance(svg,bytes):svg=svg.decode()
nb_path=root/'05_learning_curve.ipynb'
nb=json.loads(nb_path.read_text(encoding='utf8'))
cell=dict(cell_type='code',execution_count=1+max(c.get('execution_count',0) or 0 for c in nb['cells']),metadata={},source=('%pip -q install reportlab\n'+plot).splitlines(True),outputs=[dict(output_type='display_data',data={'image/svg+xml':svg,'text/plain':['Learning curves, two student splits']},metadata={})])
nb['cells'].insert(-1,cell)
nb_path.write_text(json.dumps(nb,ensure_ascii=False),encoding='utf8')
