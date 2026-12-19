"""Build a self-contained Colab notebook from the executed RQ2 experiment."""

import json
from pathlib import Path

HERE = Path(__file__).parent
source = (HERE / "moocradar_rq2_experiment.py").read_text(encoding="utf-8")
source = source.split('if __name__ == "__main__":')[0]
report = json.loads((HERE / "Результаты MoocRadar RQ2" / "moocradar_rq2_results.json").read_text(encoding="utf-8"))
metrics = report["metrics_on_same_test_targets"]
contrast = report["paired_contrast"]


def md(body):
    return {"cell_type": "markdown", "metadata": {}, "source": body.splitlines(keepends=True)}


def code(body):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": body.splitlines(keepends=True)}


table = "| Модель | Logloss ↓ | Brier ↓ | AUC ↑ |\n|---|---:|---:|---:|\n"
for key, label in (("task_prior", "Сложность задания"), ("same", "История своего курса"), ("all", "История всех курсов")):
    row = metrics[key]
    table += f"| {label} | {row['logloss']:.5f} | {row['brier']:.5f} | {row['auc']:.5f} |\n"

intro = """# MoocRadar: помогают ли ответы в других курсах? (RQ2)

**Задача.** Для первой отправки ответа предсказать вероятность `is_correct = 1`, пользуясь только событиями со строго более ранним `submit_time`. Сравниваются одни и те же целевые попытки и студенты. Порог истории — не менее 20 предыдущих ответов; у студента уже должен быть хотя бы один ответ из другого курса.

**Источники:** оригинальный `student-problem-fine.json` (журнал ответов) и `problem.json` (метаданные задания с `course_id`) из [авторского архива MoocRadar](https://github.com/THU-KEG/MOOC-Radar#data-access). Производный CSV без курсов для RQ2 не подходит.

**Что сравнивается:**
1. Сглаженная доля правильных ответов на задание, рассчитанная только на обучающих студентах.
2. Логистическая регрессия: эта доля + курс цели + сводка прежних ответов в том же курсе.
3. Та же модель и дополнительно сводка ответов в других курсах.

`same_n` и `other_n` — `log(1 + число ответов)`, `rate` — доля правильных ответов, `last5` — доля правильных среди последних пяти, `gap_days` — время от последнего ответа, `other_courses` — `log(1 + число других курсов)`. Отбор, признаки и обе модели заданы в коде ниже. Это сравнение **информации из других курсов**, не сравнение архитектур.

**Структура строк:** цель содержит `user_id`, `time`, `problem_id`, `course_id`, `target` и признаки только из `previous_events`. `is_correct` текущей попытки не входит в признаки; попытки с той же меткой времени не попадают в историю. Одинаковое время двух первых меток задания исключается из целей как неоднозначный порядок.

**Ограничение:** этот файл MoocRadar содержит один тип событий — ответы. Курсов несколько, но он не проверяет пользу гетерогенных событий (видео, клики и т. п.). Поэтому эксперимент отвечает только на RQ2. Сравнение наблюдательное: улучшение прогноза не доказывает причинный эффект обучения в других курсах.
"""

find_files = """from pathlib import Path

# В Colab положите оба исходных файла в «Мой диск/Скоринг ответов студентов/Данные».
# Если они уже лежат в другой папке, укажите её в DATA_DIR.
try:
    from google.colab import drive
    drive.mount('/content/drive')
    DATA_DIR = Path('/content/drive/MyDrive/Скоринг ответов студентов/Данные')
    OUTPUT_DIR = Path('/content/drive/MyDrive/Скоринг ответов студентов/Результаты MoocRadar RQ2')
except ImportError:
    DATA_DIR = Path(r'C:/Users/User/Downloads')
    OUTPUT_DIR = Path('Результаты MoocRadar RQ2')

PROBLEM_PATH = DATA_DIR / 'problem.json'
SEQUENCE_PATH = DATA_DIR / 'student-problem-fine.json'
for p in (PROBLEM_PATH, SEQUENCE_PATH):
    if not p.exists():
        raise FileNotFoundError(f'Нет {p}. Скачайте оригинальные файлы по ссылке выше и укажите DATA_DIR.')
    print(p.name, p.stat().st_size, 'bytes')
"""

run_cell = """report = run(PROBLEM_PATH, SEQUENCE_PATH, OUTPUT_DIR)
assert report['selection']['selected_targets'] == 17656
assert report['problem_sha256'] == 'DF343915A7021169D462871EEA514B504B247F6145065971FA0F4DBB295DCCD1'
assert report['sequence_sha256'] == 'B3C9DADDA6A60FB720EF48CA2E639CAE9C33A47708C31B0C1F54361B6C0E31A4'
print('Файлы и число целей совпадают с проверенным запуском.')
"""

view_cell = """import pandas as pd
from IPython.display import display

prediction_file = OUTPUT_DIR / 'moocradar_rq2_predictions.csv'
pred = pd.read_csv(prediction_file)
display(pred.head(10))
display(pd.DataFrame(report['metrics_on_same_test_targets']).T)
print('Пример последовательности по студенту (первые пять событий):')
user_id, targets = next(iter(report['sample_user_dictionary'].items()))
time, target, previous_events = targets[0]
print({'user_id': user_id, 'time': time, 'target': target,
       'previous_events': previous_events[:5], 'total_previous_events': len(previous_events)})
"""

plot_cell = """import matplotlib.pyplot as plt

m = report['metrics_on_same_test_targets']
labels = ['Задание', 'Свой курс', 'Все курсы']
values = [m[k]['logloss'] for k in ('task_prior', 'same', 'all')]
plt.figure(figsize=(7, 4))
plt.plot(labels, values, marker='o', linewidth=2)
plt.ylabel('Logloss на одной тестовой выборке (меньше — лучше)')
plt.ylim(min(values) - 0.02, max(values) + 0.02)
plt.grid(axis='y', alpha=.3)
for x, y in zip(labels, values):
    plt.annotate(f'{y:.4f}', (x, y), xytext=(0, 7), textcoords='offset points', ha='center')
plt.show()
"""

conclusion = f"""## Проверенный результат

Отобрано **{report['selection']['selected_targets']:,}** первых попыток у **{report['selection']['selected_users']}** студентов. По студентам разделено на **{contrast['train_targets']:,}** обучающих и **{contrast['test_targets']:,}** тестовых попыток; тестовых студентов **{contrast['test_users']}**.

{table}

Разница logloss «все курсы − свой курс» = **{contrast['delta_all_minus_same_logloss']:.5f}**. 95% интервал бутстрэпа по студентам: **[{contrast['user_bootstrap_95pct'][0]:.5f}, {contrast['user_bootstrap_95pct'][1]:.5f}]**. Поскольку интервал включает 0, этот опыт даёт только предварительный сигнал возможной пользы межкурсовой истории. Для устойчивого вывода нужны несколько разбиений по студентам и последовательный baseline.

По шести курсам с не менее чем 20 тестовыми попытками macro logloss (каждый курс имеет одинаковый вес) равен **{contrast['macro_logloss_on_courses_with_20_test_targets']['same']:.5f}** для своего курса и **{contrast['macro_logloss_on_courses_with_20_test_targets']['all']:.5f}** для всех курсов. Метрика также ниже при добавлении межкурсовой истории, но по отдельным курсам эффект разнонаправленный.

**Читать результаты:** `moocradar_rq2_results.json` содержит метрики, протокол и пример истории; `moocradar_rq2_predictions.csv` содержит индивидуальные прогнозы для всех целей с признаком `split`. Финальные метрики вычисляются только по `split=test`.
"""

notebook = {"nbformat": 4, "nbformat_minor": 5,
            "metadata": {"colab": {"name": "MoocRadar — перенос между курсами (RQ2).ipynb"},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}},
            "cells": [md(intro), md("## 1. Пути к двум исходным файлам"), code(find_files),
                      md("## 2. Полный код отбора, признаков, обучения и оценки"), code(source),
                      md("## 3. Запуск эксперимента"), code(run_cell),
                      md("## 4. Реальные строки и история одного пользователя"), code(view_cell),
                      md("## 5. График сравнения"), code(plot_cell), md(conclusion)]}

dest = HERE / "MoocRadar — перенос между курсами (RQ2).ipynb"
dest.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(dest)
