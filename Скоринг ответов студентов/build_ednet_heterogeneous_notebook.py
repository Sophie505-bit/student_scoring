"""Build the self-contained Colab notebook for the EdNet RQ1 pilot."""
import json
from pathlib import Path

ROOT = Path(__file__).parent
RESULT = ROOT / "Результаты EdNet RQ1"

def md(value):
    return {"cell_type": "markdown", "metadata": {}, "source": value.splitlines(True)}

def code(value):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": value.splitlines(True)}

def source(name):
    value = (ROOT / name).read_text(encoding="utf-8")
    return value.split('\nif __name__ == "__main__":')[0]

def build():
    result = json.loads((RESULT / "paired_audit.json").read_text(encoding="utf-8"))
    scores = result["logloss"]
    lo, hi = result["student_bootstrap_95"]
    cells = [
        md("""# EdNet-KT4: помогают ли разные типы событий предсказывать ответ? (RQ1)

Цель — правильность ответа при первом открытии блока. Метка восстанавливается по последующим respond и submit. Вход модели обрезан строго до открытия блока, поэтому ответ на цель не виден. Для каждой цели требуется минимум 20 прежних проверенных ответов.

Это пилот на одной фиксированной выборке студентов. Данные не содержат сопоставимых курсов, поэтому RQ2 здесь не проверяется. Числа в конце получены локально; кодовые ячейки этой копии в Colab ещё не выполнялись.
"""),
        md("""## Схема событий

| Событие | Поля | Смысл |
|---|---|---|
| submit | timestamp, item_id=b… | Завершение блока; уже известный результат прошлой отправки |
| respond, erase_choice | item_id=q…, user_answer, source, platform | Выбор или удаление варианта |
| play_audio, pause_audio | item_id=b…, cursor_time, source, platform | Действия с аудио и позиция записи |
| play_video, pause_video | item_id=l…, cursor_time, source, platform | Действия с лекцией |
| enter, quit | item_id, source, platform | Вход или выход из материала |

questions.csv содержит question_id, bundle_id, правильный вариант и часть TOEIC. Правильный вариант применяется только для восстановления метки, не подаётся как вход модели.

Дополнительный поток использует one-hot тип действия (13), тип объекта (6), source (10, включая пустое значение), platform (3), user_answer (5), cursor_time и индикатор его наличия (2), всего 39 числовых признаков. Точный item_id подаётся отдельно через обучаемое представление. Не встречавшиеся в обучении ID получают нулевой код. Недостающие позиции дополняются нулями до 20 событий; длина хранится отдельно.
"""),
        code("""from pathlib import Path
if not Path('ednet_regions.zip').exists():
    from google.colab import files
    files.upload()
assert Path('ednet_regions.zip').exists()
"""),
        code("""import csv, io, zipfile
with zipfile.ZipFile('ednet_regions.zip') as archive:
    name = next(n for n in archive.namelist() if n.startswith('u') and n.endswith('.csv'))
    with archive.open(name) as file:
        sample = list(csv.DictReader(io.TextIOWrapper(file, encoding='utf-8-sig')))[:6]
print('Реальный файл:', name)
for row in sample:
    print(row)
"""),
        md("""## Подготовка данных

Поток submit сохраняет до 20 прежних отправок с известными на тот момент результатами. Другой поток содержит до 20 последних событий, кроме submit. Для каждой цели оба потока обрываются при первом открытии блока.
"""),
        code(source("ednet_heterogeneous_prepare.py")),
        code("""prepare('ednet_regions.zip', 'ednet_heterogeneous_inputs.npz', 'audit.json')
print(Path('audit.json').read_text(encoding='utf-8')[:3000])
"""),
        md("""## Обучение и парное сравнение

Студенты делятся на обучающих, валидационных и тестовых. Обе сети имеют одинаковую архитектуру. В submit_only дополнительный поток заполнен нулями; в heterogeneous он содержит реальные прочие действия. Тестовые цели совпадают. Эпоха выбирается без тестовых меток, затем каждая сеть обучается дважды с разной инициализацией.
"""),
        code(source("ednet_heterogeneous_pilot.py")),
        code("""run('ednet_heterogeneous_inputs.npz', 'ednet_rq1_results')
"""),
        md("""## Проверка результатов

Прогнозы соединяются по индексу целевой строки. Интервал для разницы log loss вычисляется повторной выборкой студентов со всеми их попытками.
"""),
        code(source("ednet_heterogeneous_audit.py")),
        code("""audit('ednet_rq1_results')
"""),
        md("""## Зафиксированный результат локального пилота

| Модель | Log loss, меньше лучше |
|---|---:|
| Логистическая регрессия, базовые признаки | %.5f |
| Та же сеть, только отправки | %.5f |
| Та же сеть, отправки и другие действия | %.5f |

Разница «гетерогенные − только отправки»: **%+.5f**. Парный 95%% интервал по студентам: **[%+.5f; %+.5f]**. Тест: %d ответов у %d студентов.

Это один пилотный split; он не даёт окончательного ответа о Perseus.
""" % (scores["logistic_base"], scores["submit_only"], scores["heterogeneous"],
       result["heterogeneous_minus_submit_only"], lo, hi, result["test_targets"], result["test_students"])),
        code("""import zipfile
with zipfile.ZipFile('ednet_rq1_results.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
    for name in ['audit.json', 'ednet_rq1_results/protocol.json',
                 'ednet_rq1_results/validation.csv', 'ednet_rq1_results/metrics.csv',
                 'ednet_rq1_results/predictions.csv', 'ednet_rq1_results/paired_audit.json']:
        archive.write(name)
from google.colab import files
files.download('ednet_rq1_results.zip')
"""),
    ]
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"colab": {"provenance": []},
                       "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
          "cells": cells}
    path = ROOT / "EdNet — гетерогенные события и ответы (RQ1).ipynb"
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(path, len(cells), "cells")

if __name__ == "__main__":
    build()

