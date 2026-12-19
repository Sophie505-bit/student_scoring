"""Build the self-contained Colab notebook for extended GRU runs."""

import json
from pathlib import Path

here = Path(__file__).parent
source = (here / "moocradar_gru_extended.py").read_text(encoding="utf-8").split('if __name__ == "__main__":')[0]


def md(content):
    return {"cell_type": "markdown", "metadata": {}, "source": content.splitlines(keepends=True)}


def code(content):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": content.splitlines(keepends=True)}


intro = """# MoocRadar: GRU, дополнительные эпохи и размер пакета

**Цель:** продолжить [предыдущий опыт с GRU](https://colab.research.google.com/drive/1v07kAwX-wnkfjtnDuDnTP-U5clWC9i4X): в нём все варианты выбирали последнюю допустимую, 12-ю эпоху. Теперь проверяем до 24 эпох и два размера пакета (256 и 1024). Скорость обучения фиксирована на 0.003, выбранной во всех предыдущих разбиениях. Это последующая, явно помеченная настройка; сравнение с предыдущим опытом носит исследовательский характер.

Внешние пять разбиений по студентам и **17 656 целевых попыток у 326 студентов** оставлены прежними. Для каждой цели история содержит только строго более ранние ответы. При настройке GRU 20% студентов из **внешней обучающей части** выделяются на валидацию; тестовые студенты в подборе не участвуют. Оценка сложности задания для валидации пересчитывается только по внутренним обучающим студентам. После выбора настроек модель обучается заново на всей внешней обучающей части и проверяется на прежних тестовых студентах. Итоговый прогноз `ensemble` — средняя вероятность трёх новых запусков.

Варианты: `same` — история своего курса; `all` — история всех курсов. Сравнение с простой логистической моделью использует тот же `stability_metrics.csv` и те же тестовые попытки. **MoocRadar в этой выборке содержит ответы одного типа:** это опыт о переносе между курсами (RQ2), а не о пользе гетерогенных типов событий (RQ1).

В каждом внешнем разбиении размер пакета и эпоха выбираются только по внутренней валидации. После выбора выполняются три новые инициализации. Это ограниченный поиск, а не исчерпывающая настройка GRU. Разбиения тестовых студентов пересекаются; их нельзя считать пятью независимыми выборками. Результаты и полные прогнозы записываются в ZIP. Скачайте его сразу после завершения: папка `/content` временная.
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

run_cell = """OUTPUT = Path('/content/moocradar_gru_extended_results')
comparison = run(INPUT, BASELINE, OUTPUT)
print('АРХИВ:', OUTPUT / 'moocradar_gru_extended_results.zip')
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
from google.colab import files
archive = OUTPUT / 'moocradar_gru_extended_results.zip'
display(FileLink(str(archive)))
files.download(str(archive))
"""

result_path = here / "Результаты MoocRadar RQ2" / "Устойчивость" / "GRU дополнительные эпохи" / "full_comparison.csv"
result_note = "## 7. Зафиксированный результат локального запуска\n\nРезультатов пока нет."
if result_path.exists():
    import csv
    rows = list(csv.DictReader(result_path.open(encoding="utf-8")))
    lines = ["## 7. Зафиксированный результат локального запуска",
             "", "Этот расчёт выполнен локально на CPU. Colab не выделил серверную среду ни для T4, ни для CPU. Кодовые ячейки этого экземпляра Colab пока не выполнялись; приведённые ниже числа взяты из сохранённого локального архива, а не из вывода Colab.",
             "", "| Разбиение | Целей | Порядок ответов, все курсы | GRU, свой курс | GRU, все курсы |",
             "|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['seed']} | {row['test_targets']} | {float(row['ordered_all']):.5f} | {float(row['gru_same_ensemble']):.5f} | {float(row['gru_all_ensemble']):.5f} |")
    lines += ["", "**Средний logloss:** модель с порядком ответов — 0.43116; GRU со всеми курсами — 0.43189. Меньше лучше. Разница мала; по парному бутстрэпу студентов отдельно в каждом разбиении интервалы разности включают ноль.",
              "", "Полные прогнозы, метрики, кривые валидации и проверка совпадения тестовых строк лежат в `moocradar_gru_extended_results.zip` в [папке 05 на Google Диске](https://drive.google.com/drive/folders/1cwck_s09Xwjc2uLxLselTVb03Xz1etze)."]
    result_note = "\n".join(lines)

notebook = {"nbformat": 4, "nbformat_minor": 5,
            "metadata": {"colab": {"name": "MoocRadar — GRU, дополнительные эпохи.ipynb"},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}},
            "cells": [md(intro), md("## 1. Загрузить подготовленные данные"), code(upload),
                      md("## 2. Код полного эксперимента"), code(source),
                      md("## 3. Валидация, повторное обучение и прогнозы"), code(run_cell),
                      md("## 4. Числа и примеры прогнозов"), code(view),
                      md("## 5. График сравнения"), code(plot),
                      md("## 6. Сохранить полный архив результатов"), code(download),
                      md(result_note),
                      md("**Правило интерпретации:** тестовый набор не используется при выборе размера пакета и эпохи. Итоговый `ensemble` — среднее трёх инициализаций. Сравнивайте модели внутри одного разбиения; среднее по пяти пересекающимся разбиениям — описательная сводка, не независимый доверительный интервал.")]}

dest = here / "MoocRadar — GRU, дополнительные эпохи.ipynb"
dest.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(dest)
