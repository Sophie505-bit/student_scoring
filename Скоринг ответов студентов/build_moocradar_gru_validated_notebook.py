"""Build the self-contained Colab notebook for validated GRU runs."""

import json
from pathlib import Path

here = Path(__file__).parent
source = (here / "moocradar_gru_validated.py").read_text(encoding="utf-8").split('if __name__ == "__main__":')[0]


def md(content):
    return {"cell_type": "markdown", "metadata": {}, "source": content.splitlines(keepends=True)}


def code(content):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": content.splitlines(keepends=True)}


intro = """# MoocRadar: GRU с валидацией и повторными запусками

**Цель:** проверить, изменится ли вывод [первого опыта с GRU](https://colab.research.google.com/drive/1YdL59EzhjNykSuZ6h__zbpm5jEpFwtS8), если выбрать скорость обучения и число эпох на отдельных студентах, затем повторить обучение с тремя инициализациями.

Внешние пять разбиений по студентам и **17 656 целевых попыток у 326 студентов** оставлены прежними. Для каждой цели история содержит только строго более ранние ответы. При настройке GRU 20% студентов из **внешней обучающей части** выделяются на валидацию; тестовые студенты в подборе не участвуют. Оценка сложности задания для валидации пересчитывается только по внутренним обучающим студентам. После выбора настроек модель обучается заново на всей внешней обучающей части и проверяется на прежних тестовых студентах. Итоговый прогноз `ensemble` — средняя вероятность трёх новых запусков.

Варианты: `same` — история своего курса; `all` — история всех курсов. Сравнение с простой логистической моделью использует тот же `stability_metrics.csv` и те же тестовые попытки. **MoocRadar в этой выборке содержит ответы одного типа:** это опыт о переносе между курсами (RQ2), а не о пользе гетерогенных типов событий (RQ1).

Настройка намеренно ограничена: скрытый размер 32, скорости обучения 0.001/0.003, максимум 12 эпох. Это ещё не полный поиск архитектуры. Разбиения тестовых студентов пересекаются; их нельзя считать пятью независимыми выборками.
"""

upload = """from pathlib import Path
from google.colab import files

INPUT = Path('/content/moocradar_gru_inputs.npz')
BASELINE = Path('/content/stability_metrics.csv')
if not INPUT.exists() or not BASELINE.exists():
    print('Загрузите moocradar_gru_inputs.npz и stability_metrics.csv из папки проекта')
    files.upload()
for path in (INPUT, BASELINE):
    assert path.exists(), f'Нет файла {path.name}'
    print(path.name, path.stat().st_size, 'bytes')
"""

run_cell = """OUTPUT = Path('/content/moocradar_gru_validated_results')
comparison = run(INPUT, BASELINE, OUTPUT)
"""

view = """import pandas as pd
from IPython.display import display

comparison = pd.read_csv(OUTPUT / 'comparison.csv')
display(comparison.round(5))
print('Средняя разница logloss: GRU все курсы − GRU свой курс:',
      round(comparison['all_minus_same'].mean(), 5))
print('Средняя разница logloss: GRU все курсы − обычная модель все курсы:',
      round(comparison['gru_all_minus_summary_all'].mean(), 5))
display(pd.read_csv(OUTPUT / 'selection.csv').round(5))
display(pd.read_csv(OUTPUT / 'metrics.csv').head(12).round(5))
display(pd.read_csv(OUTPUT / 'predictions.csv.gz').head(10))
"""

plot = """import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8, 4))
for col, label in [('summary_same', 'Обычная: свой курс'),
                   ('summary_all', 'Обычная: все курсы'),
                   ('gru_same_ensemble', 'GRU: свой курс'),
                   ('gru_all_ensemble', 'GRU: все курсы')]:
    ax.plot(comparison['seed'], comparison[col], marker='o', label=label)
ax.set(xlabel='Разбиение по студентам', ylabel='Logloss, меньше лучше',
       xticks=list(comparison['seed']))
ax.grid(axis='y', alpha=.3)
ax.legend()
plt.show()
"""

download = """from IPython.display import FileLink, display
display(FileLink(str(OUTPUT / 'moocradar_gru_validated_results.zip')))
"""

notebook = {"nbformat": 4, "nbformat_minor": 5,
            "metadata": {"colab": {"name": "MoocRadar — GRU с валидацией и повторами.ipynb"},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}},
            "cells": [md(intro), md("## 1. Загрузить подготовленные данные"), code(upload),
                      md("## 2. Код полного эксперимента"), code(source),
                      md("## 3. Валидация, повторное обучение и прогнозы"), code(run_cell),
                      md("## 4. Числа и примеры прогнозов"), code(view),
                      md("## 5. График сравнения"), code(plot),
                      md("## 6. Сохранить полный архив результатов"), code(download),
                      md("**Правило интерпретации:** тестовый набор не используется при выборе скорости обучения и эпохи. Итоговый `ensemble` — среднее трёх инициализаций. Сравнивайте модели внутри одного разбиения; среднее по пяти пересекающимся разбиениям — описательная сводка, не независимый доверительный интервал.")]}

dest = here / "MoocRadar — GRU с валидацией и повторами.ipynb"
dest.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(dest)
