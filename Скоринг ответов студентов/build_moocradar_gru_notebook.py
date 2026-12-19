"""Build self-contained Colab GRU experiment notebook."""

import json
from pathlib import Path

HERE = Path(__file__).parent
source = (HERE / "moocradar_gru_train.py").read_text(encoding="utf-8").split('if __name__ == "__main__":')[0]


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)}


def code(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": s.splitlines(keepends=True)}


intro = """# MoocRadar: GRU против обычных бейзлайнов

**Вопрос:** улучшает ли нейросетевая обработка последовательности прогноз правильности первой попытки, если всё остальное (цели, студенты, временное правило и разбиения) совпадает с [предыдущим опытом](https://colab.research.google.com/drive/1dMtTwQECSMHwtkZVLjXQnCfl259NY0Ho)?

Входной файл `moocradar_gru_inputs.npz` получен из оригинальных `problem.json` и `student-problem-fine.json` кодом `moocradar_gru_prepare.py`. В нём **17 656 целей**, для каждой — не более 20 строго предыдущих ответов, а также признаки, рассчитанные по обучающим студентам отдельно для каждого seed. `stability_metrics.csv` — уже измеренные обычные бейзлайны на ровно тех же пяти разбиениях. Оба файла лежат в папке проекта на Диске.

GRU: один слой, 32 скрытых компонента, 8 эпох; одинаковые настройки и бюджет для вариантов «свой курс» и «все курсы». На входе каждого прежнего события: правильность, прошедшее время, совпадение курса и маска наличия события. Конечное состояние GRU соединяется с той же базовой сводкой, которую получают обычные модели. **Текущий ответ не попадает в историю.**

Этот опыт измеряет прогноз, а не причинное влияние курсов. Вариант MoocRadar содержит только события ответов, поэтому не отвечает на вопрос о гетерогенных событиях.
"""

upload = """from pathlib import Path
from google.colab import files

INPUT = Path('/content/moocradar_gru_inputs.npz')
BASELINE = Path('/content/stability_metrics.csv')
if not INPUT.exists() or not BASELINE.exists():
    print('Выберите два файла: moocradar_gru_inputs.npz и stability_metrics.csv')
    files.upload()
for path in (INPUT, BASELINE):
    assert path.exists(), f'Нет файла {path.name}'
    print(path.name, path.stat().st_size, 'bytes')
"""

run_cell = """OUTPUT = Path('/content/moocradar_gru_results')
protocol = run(INPUT, BASELINE, OUTPUT)
"""

view = """import pandas as pd
from IPython.display import display

comparison = pd.read_csv(OUTPUT / 'gru_comparison.csv')
display(comparison.round(5))
print('Средняя разница logloss: GRU все курсы − GRU свой курс:',
      round(comparison['gru_all_minus_gru_same'].mean(), 5))
print('Средняя разница logloss: GRU все курсы − сводки все курсы:',
      round(comparison['gru_all_minus_summary_all'].mean(), 5))
display(pd.read_csv(OUTPUT / 'gru_predictions.csv').head(10))
"""

plot = """import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8, 4))
for column, label in [('summary_same', 'Сводки: свой курс'),
                      ('summary_all', 'Сводки: все курсы'),
                      ('gru_same', 'GRU: свой курс'),
                      ('gru_all', 'GRU: все курсы')]:
    ax.plot(comparison['seed'], comparison[column], marker='o', label=label)
ax.set(xlabel='Разбиение (seed)', ylabel='Logloss, меньше лучше', xticks=list(comparison['seed']))
ax.grid(axis='y', alpha=.3)
ax.legend()
plt.show()
"""

download = """from google.colab import files
files.download(str(OUTPUT / 'moocradar_gru_results.zip'))
"""

notebook = {"nbformat": 4, "nbformat_minor": 5,
            "metadata": {"colab": {"name": "MoocRadar — GRU на пяти разбиениях.ipynb"},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}},
            "cells": [md(intro), md("## 1. Загрузить два компактных входных файла"), code(upload),
                      md("## 2. Полный код GRU и оценки"), code(source),
                      md("## 3. Обучение и прогнозы"), code(run_cell),
                      md("## 4. Сравнение на одинаковых тестовых попытках"), code(view),
                      md("## 5. Линейный график"), code(plot),
                      md("## 6. Скачать воспроизводимые результаты"), code(download),
                      md("**Интерпретация:** сравнивайте разницы внутри одного seed. Разные seed имеют пересекающихся студентов, поэтому пять строк нельзя трактовать как независимые выборки. Одной инициализации GRU на разбиение недостаточно для окончательного вывода о превосходстве архитектуры.")]}
dest = HERE / "MoocRadar — GRU на пяти разбиениях.ipynb"
dest.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(dest)
