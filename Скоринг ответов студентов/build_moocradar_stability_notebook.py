"""Build self-contained Colab notebook for the five-split MoocRadar RQ2 audit."""

import csv
import json
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE / "Результаты MoocRadar RQ2" / "Устойчивость"
base = (HERE / "moocradar_rq2_experiment.py").read_text(encoding="utf-8").split('if __name__ == "__main__":')[0]
stability = (HERE / "moocradar_rq2_stability.py").read_text(encoding="utf-8").split('if __name__ == "__main__":')[0]
stability = stability.replace("from moocradar_rq2_experiment import (auc, build_targets, fit_logistic, losses,\n                                       make_matrix, task_prior, user_split)\n", "")
data = list(csv.DictReader((RESULTS / "stability_metrics.csv").open(encoding="utf-8")))
report = json.loads((RESULTS / "stability_results.json").read_text(encoding="utf-8"))


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)}


def code(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": s.splitlines(keepends=True)}


intro = """# MoocRadar: повторная проверка переноса между курсами

Для **пяти разбиений по студентам** (seed 42–46) берутся одни и те же правила выбора первых попыток: минимум 20 ответов со строго более ранним временем и хотя бы один прошлый ответ в другом курсе. Внутри каждого разбиения все модели получают одинаковые целевые попытки. Исходные данные — оригинальные `problem.json` и `student-problem-fine.json` из [архива авторов MoocRadar](https://github.com/THU-KEG/MOOC-Radar#data-access), которые уже лежат в папке «Скоринг ответов студентов / Данные».

Сравниваем сводки прежних ответов в своём курсе и во всех курсах. Дополнительно проверяем простую модель, которой явно виден **порядок последних 20 событий**: правильность, прошедшее время, совпадение курса и маска присутствия. Отсутствующие события дополняются нулями. Это **упорядоченная логистическая регрессия, не GRU**. Она полезна как контроль, но для полноценного нейросетевого baseline потребуется отдельный GRU/Transformer-опыт.

Метрика logloss: меньше лучше. Все цифры ниже уже получены при локальном выполнении кода; ячейки Colab можно запустить повторно.
"""

paths = """from pathlib import Path
try:
    from google.colab import drive
    drive.mount('/content/drive')
    data_dir = Path('/content/drive/MyDrive/Скоринг ответов студентов/Данные')
    output_dir = Path('/content/drive/MyDrive/Скоринг ответов студентов/Результаты MoocRadar RQ2/Устойчивость')
except ImportError:
    data_dir = Path(r'C:/Users/User/Downloads')
    output_dir = Path('Результаты MoocRadar RQ2/Устойчивость')
problem_path = data_dir / 'problem.json'
sequence_path = data_dir / 'student-problem-fine.json'
for path in (problem_path, sequence_path):
    assert path.exists(), f'Не найден файл {path}'
    print(path, path.stat().st_size)
"""

run_cell = """report = run(problem_path, sequence_path, output_dir)
assert report['selection']['selected_targets'] == 17656
print('Результаты сохранены в', output_dir)
"""

view = """import pandas as pd
from IPython.display import display
metrics = pd.read_csv(output_dir / 'stability_metrics.csv')
display(metrics.pivot(index='seed', columns='model', values='logloss').round(5))
pred = pd.read_csv(output_dir / 'stability_predictions.csv')
display(pred.head(10))
"""

plot = """import matplotlib.pyplot as plt
wide = metrics.pivot(index='seed', columns='model', values='logloss')
fig, ax = plt.subplots(figsize=(8, 4))
for name, label in [('summary_same', 'Сводки: свой курс'),
                    ('summary_all', 'Сводки: все курсы'),
                    ('ordered_same', 'Порядок: свой курс'),
                    ('ordered_all', 'Порядок: все курсы')]:
    ax.plot(wide.index, wide[name], marker='o', label=label)
ax.set(xlabel='Разбиение (seed)', ylabel='Logloss, меньше лучше', xticks=list(wide.index))
ax.grid(axis='y', alpha=.3)
ax.legend()
plt.show()
"""

table = "| Seed | Тестовых попыток | Сводки: свой курс | Сводки: все курсы | Порядок: свой курс | Порядок: все курсы |\n|---:|---:|---:|---:|---:|---:|\n"
for seed in report["seeds"]:
    x = {r["model"]: r for r in data if int(r["seed"]) == seed}
    table += f"| {seed} | {int(x['summary_same']['test_targets']):,} | {float(x['summary_same']['logloss']):.5f} | {float(x['summary_all']['logloss']):.5f} | {float(x['ordered_same']['logloss']):.5f} | {float(x['ordered_all']['logloss']):.5f} |\n"
diff = report["mean_paired_differences"]
conclusion = f"""## Проверенный результат

{table}

Сводки других курсов улучшают обычную регрессию на всех пяти разбиениях. Средняя парная разница logloss = **{diff['summary_all_minus_same']:.5f}**. Для модели с порядком разница **{diff['ordered_all_minus_same']:.5f}** и меняет знак между разбиениями; добавка порядка к модели «все курсы» даёт среднюю разницу **{diff['ordered_all_minus_summary_all']:.5f}**. Это пока описательные результаты: тестовые группы пересекаются между seed и не образуют независимые повторы. Следующий отдельный шаг — полноценный GRU на тех же целях и разбиениях.
"""

notebook = {"nbformat": 4, "nbformat_minor": 5,
            "metadata": {"colab": {"name": "MoocRadar — устойчивость переноса и порядок событий.ipynb"},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}},
            "cells": [md(intro), md("## 1. Два исходных файла"), code(paths),
                      md("## 2. Отбор целей и обычные модели"), code(base),
                      md("## 3. Повторные разбиения и модель с порядком"), code(stability),
                      md("## 4. Повторный запуск"), code(run_cell),
                      md("## 5. Все метрики и индивидуальные прогнозы"), code(view),
                      md("## 6. Линейный график"), code(plot), md(conclusion)]}
dest = HERE / "MoocRadar — устойчивость переноса и порядок событий.ipynb"
dest.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(dest)
