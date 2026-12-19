"""Build the Colab notebook for the matched EdNet Perseus-vs-GRU pilot."""
import json
from pathlib import Path

ROOT = Path(__file__).parent
RESULT = ROOT / "Результаты EdNet Perseus" / "Сравнение"
FILES = [
    "ednet_heterogeneous_prepare.py",
    "ednet_heterogeneous_pilot.py",
    "ednet_perseus_unify.py",
    "ednet_perseus_vs_gru.py",
    "ednet_perseus_audit.py",
    "ednet_perseus_tie_audit.py",
    "perseus_pinned/__init__.py",
    "perseus_pinned/base.py",
    "perseus_pinned/bert.py",
    "perseus_pinned/LICENSE",
]

def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}

def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": s.splitlines(True)}

def build():
    result = json.loads((RESULT / "paired_audit.json").read_text(encoding="utf-8"))
    metrics = result["metrics"]
    comp = result["comparisons"]["perseus_bert_minus_gru"]
    lo, hi = comp["student_bootstrap_95"]
    tie = json.loads((RESULT / "tie_sensitivity.json").read_text(encoding="utf-8"))
    cells = [
        md("""# EdNet-KT4: модуль Perseus и GRU на одинаковой истории

Прогнозируем правильность первого ответа на вопрос в момент первого открытия блока. У каждой цели не менее 20 прежних проверенных ответов; все входные события строго раньше открытия. Используем ту же когорту и тот же test split, что в предыдущем опыте EdNet RQ1.

Сравниваем официальный модуль истории BERT из Perseus, зафиксированный на коммите abcb36873ea791fa7e15c63cb8ac3036ed7fb401, с GRU. **Это проверка модуля истории Perseus, а не запуск полного YAML-конвейера фреймворка.** Код модуля сохранён с лицензией Apache-2.0; изменён только локальный импорт.

Результаты внизу получены локально на CPU. Эта копия Colab содержит код для повторения; её ячейки в Colab ещё не выполнялись.
"""),
        md("""## Формат данных и сравнение

Для одной цели объединяем последние 20 отправок и последние 20 других событий, сортируем их по времени. Получается до 40 событий, затем добавляется токен контекста целевого задания. Отправки и прочие действия проходят через разные числовые энкодеры. Прочие действия несут тип, вид объекта, source, platform, user_answer, cursor_time и промежуток до цели; точный item_id в этом пилоте не используется — предыдущее сравнение показало, что он ухудшал модель.

Обе архитектуры получают **одинаковые** энкодеры событий, числовые признаки цели, историю, обучающих и тестовых студентов. Отличается только обработка последовательности: GRU или официальный Perseus BERT Aggregator. Размер представления 32, максимум 30 эпох, эпоха выбирается по отдельным валидационным студентам, два финальных запуска. Число параметров разное: примерно 8,3 тыс. у GRU и 16,1 тыс. у Perseus.

События с одинаковой меткой времени внутри истории имеют зафиксированный технический порядок; в исходных данных их точная очередность неизвестна. Такую ситуацию имеют 5 329 из 35 203 целей. На момент прогноза событий с равной или более поздней меткой времени нет.
"""),
        code("""from pathlib import Path
if not Path('ednet_regions.zip').exists() or not Path('ednet_rq1_pilot_results.zip').exists():
    from google.colab import files
    files.upload()
assert Path('ednet_regions.zip').exists()
assert Path('ednet_rq1_pilot_results.zip').exists()
"""),
        md("## Создание кода в среде Colab\n\nСледующая ячейка записывает исходные скрипты эксперимента и зафиксированный модуль Perseus."),
    ]
    text = "from pathlib import Path\n"
    for filename in FILES:
        content = (ROOT / filename).read_text(encoding="utf-8")
        text += "Path(%r).parent.mkdir(parents=True, exist_ok=True)\n" % filename
        text += "Path(%r).write_text(%r, encoding='utf-8')\n" % (filename, content)
    text += "print('Скрипты и лицензия записаны')\n"
    cells += [
        code(text),
        md("## Подготовка и обучение\n\nПодготовка проверяет время каждого события. Старые признаки и цели совпадают с ранее сохранённой EdNet-когортой. Затем модели обучаются на фиксированном разбиении по студентам."),
        code("""import subprocess, sys
def call(*args):
    subprocess.run([sys.executable, *args], check=True)

call('ednet_heterogeneous_prepare.py', 'ednet_regions.zip',
     'ednet_perseus_inputs.npz', 'audit.json')
call('ednet_perseus_unify.py', 'ednet_perseus_inputs.npz',
     'ednet_unified_inputs.npz', 'unified_audit.json')
"""),
        code("""call('ednet_perseus_vs_gru.py', 'ednet_unified_inputs.npz',
     'ednet_perseus_results')
"""),
        md("## Парная проверка\n\nВходной архив предыдущего пилота нужен для точной сверки 7 111 тестовых целей и сравнения с простым бейзлайном."),
        code("""import zipfile
Path('prior').mkdir(exist_ok=True)
with zipfile.ZipFile('ednet_rq1_pilot_results.zip') as archive:
    archive.extract('predictions.csv', 'prior')
call('ednet_perseus_audit.py', 'ednet_perseus_results', 'prior')
call('ednet_perseus_tie_audit.py', 'ednet_unified_inputs.npz',
     'ednet_perseus_results')
"""),
        md("""## Зафиксированный результат локального запуска

| Модель | Log loss, меньше лучше | Brier | AUC |
|---|---:|---:|---:|
| Логистическая регрессия | %.5f | %.5f | %.5f |
| GRU на общей истории | %.5f | %.5f | %.5f |
| Модуль Perseus BERT на той же истории | %.5f | %.5f | %.5f |

Парная разница «Perseus − GRU» по log loss: **%+.5f**, 95%% интервал по студентам **[%+.5f; %+.5f]**. Тест: 7 111 ответов у 43 студентов. Числа относятся к одному разбиению; для устойчивого вывода нужны повторы на других студентах и датасетах.
""" % (metrics["logistic_base"]["logloss"], metrics["logistic_base"]["brier"], metrics["logistic_base"]["auc"],
       metrics["gru"]["logloss"], metrics["gru"]["brier"], metrics["gru"]["auc"],
       metrics["perseus_bert"]["logloss"], metrics["perseus_bert"]["brier"], metrics["perseus_bert"]["auc"],
       comp["delta_logloss"], lo, hi)),
        md("""### Истории с одинаковыми метками времени

Без совпадающих меток времени: %d тестовых ответов, разница «Perseus − GRU» **%+.5f**, интервал **[%+.5f; %+.5f]**. Истории со совпадениями: %d ответов, разница **%+.5f**. Это описательная проверка после обучения, без повторного подбора модели.
""" % (tie["no_ties"]["targets"], tie["no_ties"]["perseus_minus_gru"],
       *tie["no_ties"]["student_bootstrap_95"], tie["has_ties"]["targets"],
       tie["has_ties"]["perseus_minus_gru"])),
        code("""print(Path('ednet_perseus_results/paired_audit.json').read_text(encoding='utf-8'))
"""),
        code("""import zipfile
with zipfile.ZipFile('ednet_perseus_results.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
    archive.write('audit.json')
    archive.write('unified_audit.json')
    archive.write('ednet_unified_inputs.npz')
    for path in Path('ednet_perseus_results').rglob('*'):
        if path.is_file():
            archive.write(path)
from google.colab import files
files.download('ednet_perseus_results.zip')
"""),
    ]
    notebook = {"nbformat": 4, "nbformat_minor": 5,
                "metadata": {"colab": {"provenance": []},
                             "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                "cells": cells}
    output = ROOT / "EdNet — Perseus и GRU на одинаковой истории.ipynb"
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(output, len(cells), "cells")

if __name__ == "__main__":
    build()

