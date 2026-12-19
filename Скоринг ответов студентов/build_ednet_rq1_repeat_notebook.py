"""Build the Colab notebook for the three-split EdNet RQ1 repeat."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).parent
RESULT = ROOT / "Результаты EdNet RQ1"
SCRIPTS = [
    "ednet_heterogeneous_prepare.py",
    "ednet_heterogeneous_pilot.py",
    "ednet_heterogeneous_repeats.py",
    "ednet_event_aggregate_baseline.py",
    "ednet_no_item_ablation.py",
    "ednet_rq1_multisplit_audit.py",
]

def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}

def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": s.splitlines(True)}

def build():
    with (RESULT / "Повторы" / "three_split_summary.csv").open(encoding="utf-8", newline="") as file:
        summary = list(csv.DictReader(file))
    by_seed = {int(r["seed"]): r for r in summary if r["left"] == "heterogeneous" and r["right"] == "submit_only"}
    table = "| Разбиение | Целей | Только отправки | Отправки + действия с item_id | Действия без item_id | Простая модель | Простая + счётчики действий |\n"
    table += "|---:|---:|---:|---:|---:|---:|---:|\n"
    for seed, row in by_seed.items():
        table += "| %d | %s | %.5f | %.5f | %.5f | %.5f | %.5f |\n" % (
            seed, row["test_targets"], *[float(row[x + "_logloss"]) for x in
            ("submit_only", "heterogeneous", "heterogeneous_no_item",
             "logistic_base", "logistic_event_counts")])
    mean = json.loads((RESULT / "Повторы" / "three_split_mean.json").read_text(encoding="utf-8"))
    table += "| Среднее трёх | — | %.5f | %.5f | %.5f | %.5f | %.5f |\n" % tuple(
        mean[x] for x in ("submit_only", "heterogeneous", "heterogeneous_no_item",
                          "logistic_base", "logistic_event_counts"))
    cells = [
        md("""# EdNet-KT4: повтор RQ1 на трёх разбиениях

Проверяем, помогают ли другие действия студента предсказать правильность ответа сверх истории отправок. Это продолжение пилота на той же выборке. Все цели имеют минимум 20 прошлых проверенных ответов; момент прогноза — первое открытие блока. Входные события строго раньше открытия. Разбиение по студентам.

Результаты в конце вычислены локально на CPU. Эта копия Colab содержит воспроизводимый код, но её ячейки в Colab ещё не запускались. Для повторного запуска загрузите ednet_regions.zip и выполняйте ячейки сверху вниз. Полный эксперимент может занять несколько десятков минут.
"""),
        md("""## Сравниваемые модели

1. Логистическая регрессия по сложности задания, части TOEIC, количеству и доле правильных прошлых ответов.
2. Та же простая модель плюс счётчики последних действий по типам и полям.
3. Одинаковая двухпоточная GRU: только отправки; отправки плюс другие события с точным item_id; отправки плюс другие события без точного item_id.

У всех сетей одинаковая архитектура; вариант только с отправками получает нули во втором потоке. Каждый вариант выбирает эпоху на валидационных студентах, затем обучается с двумя инициализациями. Прогнозы усредняются. Тестовые цели у вариантов одного разбиения совпадают. Между тремя разбиениями студенты могут повторяться, поэтому это проверки устойчивости, а не три независимых датасета.

Дополнительные события сохраняют тип, вид объекта, source, platform, user_answer, cursor_time и при полном варианте точный item_id. Правильный вариант целевого вопроса не передаётся сети.
"""),
        code("""from pathlib import Path
if not Path('ednet_regions.zip').exists():
    from google.colab import files
    files.upload()
assert Path('ednet_regions.zip').exists()
"""),
    ]
    writes = "from pathlib import Path\n"
    for name in SCRIPTS:
        writes += "Path(%r).write_text(%r, encoding='utf-8')\n" % (
            name, (ROOT / name).read_text(encoding="utf-8"))
    writes += "print('Созданы', %d, 'скриптов')\n" % len(SCRIPTS)
    cells += [
        md("## Код подготовки и обучения\n\nСледующая ячейка записывает исходный код эксперимента в файлы текущей среды Colab. Это те же скрипты, которыми получены локальные результаты."),
        code(writes),
        code("""import subprocess, sys
def call(*args):
    subprocess.run([sys.executable, *args], check=True)

call('ednet_heterogeneous_prepare.py', 'ednet_regions.zip',
     'ednet_heterogeneous_inputs.npz', 'audit.json')
call('ednet_heterogeneous_pilot.py', 'ednet_heterogeneous_inputs.npz',
     'ednet_rq1_results')
"""),
        code("""call('ednet_heterogeneous_repeats.py', 'ednet_heterogeneous_inputs.npz',
     'ednet_rq1_results/Повторы', '43', '44')
call('ednet_event_aggregate_baseline.py', 'ednet_heterogeneous_inputs.npz',
     'ednet_rq1_results/Повторы')
"""),
        code("""call('ednet_no_item_ablation.py', 'ednet_heterogeneous_inputs.npz',
     'ednet_rq1_results/Без точного item_id', '42', '43', '44')
call('ednet_rq1_multisplit_audit.py', 'ednet_rq1_results')
"""),
        md("## Зафиксированные результаты локального расчёта\n\nLog loss: меньше — лучше.\n\n" + table + "\nВ каждом разбиении подробный поток с точным item_id уступил отправкам. Удаление ID уменьшило проигрыш, но не дало устойчивого улучшения относительно отправок. Простая модель лучше всех трёх GRU. Этот вывод относится к данной когорте и бюджетам обучения; Perseus здесь не запускался."),
        code("""import csv
with open('ednet_rq1_results/Повторы/three_split_summary.csv', encoding='utf-8') as file:
    for row in csv.DictReader(file):
        print(row['seed'], row['left'], 'минус', row['right'],
              'разница', row['delta_logloss'],
              '95% интервал', row['bootstrap_low'], row['bootstrap_high'])
"""),
        md("## Сохранение артефактов\n\nАрхив содержит входы, протокол, кривые валидации, индивидуальные прогнозы и парные интервалы."),
        code("""import zipfile
with zipfile.ZipFile('ednet_rq1_three_splits.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
    archive.write('audit.json')
    archive.write('ednet_heterogeneous_inputs.npz')
    for path in Path('ednet_rq1_results').rglob('*'):
        if path.is_file() and path.suffix in ('.csv', '.json'):
            archive.write(path)
from google.colab import files
files.download('ednet_rq1_three_splits.zip')
"""),
    ]
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"colab": {"provenance": []},
                       "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
          "cells": cells}
    path = ROOT / "EdNet — RQ1 на трёх разбиениях.ipynb"
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(path, len(cells), "cells")

if __name__ == "__main__":
    build()

