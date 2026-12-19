"""Build a self-contained Colab notebook for EdNet repeat experiments."""
import json
from pathlib import Path

ROOT = Path(__file__).parent
RESULT = ROOT / "Результаты EdNet Perseus" / "Повторы"
FILES = [
    "ednet_heterogeneous_pilot.py",
    "ednet_perseus_vs_gru.py",
    "ednet_perseus_repeats.py",
    "ednet_perseus_repeats_audit.py",
    "perseus_pinned/__init__.py",
    "perseus_pinned/base.py",
    "perseus_pinned/bert.py",
    "perseus_pinned/LICENSE",
]


def md(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(True)}


def code(source):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": source.splitlines(True)}


def build():
    result = json.loads((RESULT / "summary.json").read_text(encoding="utf-8"))
    table = "| Разбиение | Ответов в тесте | Логистическая | GRU | Perseus |\n|---:|---:|---:|---:|---:|\n"
    for r in result["splits"]:
        m = r["metrics"]
        table += (f"| {r['seed']} | {r['test_targets']:,} | "
                  f"{m['logistic_base']['logloss']:.5f} | {m['gru']['logloss']:.5f} | "
                  f"{m['perseus_bert']['logloss']:.5f} |\n")
    mean = result["macro_split_means"]
    table += (f"| Среднее по трём разбиениям | — | {mean['logistic_base']['logloss']:.5f} | "
              f"{mean['gru']['logloss']:.5f} | {mean['perseus_bert']['logloss']:.5f} |\n")
    source_text = "from pathlib import Path\n"
    for filename in FILES:
        content = (ROOT / filename).read_text(encoding="utf-8")
        source_text += f"Path({filename!r}).parent.mkdir(parents=True, exist_ok=True)\n"
        source_text += f"Path({filename!r}).write_text({content!r}, encoding='utf-8')\n"
    source_text += "print('Скрипты и лицензия записаны')\n"
    cells = [
        md("""# EdNet: Perseus, GRU и простая модель на трёх разбиениях

Прогнозируем вероятность правильного первого ответа. На момент прогноза доступны только события **строго раньше** первого открытия блока. У каждой цели есть не менее 20 прежних проверенных ответов.

Это повторение предыдущего пилота: тот же подготовленный набор из 35 203 целей, те же признаки и модели, но новые группы обучающих, валидационных и тестовых студентов. Сравнивается официальный BERT-модуль истории Perseus, а не весь YAML-конвейер фреймворка. Код зафиксирован на коммите `abcb36873ea791fa7e15c63cb8ac3036ed7fb401`.

**Числа ниже получены локально. Кодовые ячейки этой копии Colab ещё не запускались.** Для повторения потребуется архив `ednet_perseus_results.zip` из той же папки Google Диска; в нём уже лежит проверенный массив историй. Запуск двух новых разбиений на CPU может занять существенное время.
"""),
        md("""## Что подаётся в модели

Для каждого будущего ответа берём до 20 прошлых завершённых отправок и до 20 других учебных действий. Объединяем по времени в последовательность длиной до 40; недостающие места заполняем нулями и храним реальную длину. Схемы отправки и другого действия кодируются разными слоями. GRU и Perseus получают **одни и те же** закодированные события и признаки задания; отличается способ обработки последовательности. Логистическая регрессия использует простые сводки как контроль.

В каждом разбиении студенты в train, validation и test не пересекаются. Эпоха выбирается по validation, тест не участвует в выборе. Для GRU и Perseus используются по две инициализации; вероятности усредняются.
"""),
        md("## 1. Загрузить архив прежнего опыта\n\nПри запуске ячейки выберите `ednet_perseus_results.zip`."),
        code("""from pathlib import Path
if not Path('ednet_perseus_results.zip').exists():
    from google.colab import files
    files.upload()
assert Path('ednet_perseus_results.zip').exists()
"""),
        code("""import zipfile
with zipfile.ZipFile('ednet_perseus_results.zip') as archive:
    archive.extract('ednet_unified_inputs.npz')
    audit_member = next(x for x in archive.namelist() if x.endswith('paired_audit.json'))
    Path('prior_paired_audit.json').write_bytes(archive.read(audit_member))
print('Данные и прежний аудит извлечены')
"""),
        md("## 2. Восстановить код и зафиксированную версию Perseus"),
        code(source_text),
        md("## 3. Обучить модели на новых разбиениях\n\nРазбиения 43 и 44 выполняются последовательно. Ноутбук сохраняет метрики, валидацию и прогноз для каждого тестового ответа."),
        code("""import subprocess, sys
subprocess.run([sys.executable, 'ednet_perseus_repeats.py',
                'ednet_unified_inputs.npz', 'ednet_repeats', '43', '44'], check=True)
subprocess.run([sys.executable, 'ednet_perseus_repeats_audit.py',
                'ednet_repeats', 'prior_paired_audit.json', 'ednet_repeats'], check=True)
"""),
        md("""## Результат локального запуска

Метрика — **log loss**, меньше означает более точные вероятности. Разбиение 42 было выполнено раньше; 43 и 44 добавлены сейчас. У 42 не была зафиксирована версия PyTorch, поэтому среднее по трём разбиениям следует считать описательным. Тестовые студенты между разбиениями могут пересекаться — это не три независимых датасета.

""" + table + "\nВывод: результаты нужно читать по строкам и с доверительными интервалами; один выигрыш не доказывает превосходство архитектуры.\n"),
        code("""import pandas as pd
display(pd.read_csv('ednet_repeats/summary.csv'))
print(Path('ednet_repeats/summary.json').read_text(encoding='utf-8'))
"""),
        md("## 4. Сохранить результат повторного запуска"),
        code("""with zipfile.ZipFile('ednet_perseus_repeats_results.zip', 'w', zipfile.ZIP_DEFLATED) as out:
    for path in Path('ednet_repeats').rglob('*'):
        if path.is_file():
            out.write(path)
from google.colab import files
files.download('ednet_perseus_repeats_results.zip')
"""),
    ]
    notebook = {"nbformat": 4, "nbformat_minor": 5,
                "metadata": {"colab": {"provenance": []},
                             "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                "cells": cells}
    output = ROOT / "EdNet — Perseus и GRU — повторения.ipynb"
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(output, len(cells), "cells")


if __name__ == "__main__":
    build()
