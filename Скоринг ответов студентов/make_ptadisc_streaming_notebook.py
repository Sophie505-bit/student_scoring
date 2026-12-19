"""Build a self-contained Colab notebook from the verified streaming audit."""

import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
AUDIT_SOURCE = (HERE / "ptadisc_streaming_audit.py").read_text(encoding="utf-8")
AUDIT_SOURCE = AUDIT_SOURCE.split('\nif __name__ == "__main__":')[0]


def markdown(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": source.splitlines(keepends=True)}


cells = [
    markdown("""# PTADisc: потоковый аудит двух больших курсов

**Цель:** проверить, есть ли у одних и тех же студентов разные исходные отправки в курсах C++ Programming и Python Programming, а также сколько целей имеют не менее 20 *строго более ранних отправок* с событием другого курса. Это исследование RQ2, а не обучение модели.

Используются исходные `response_log.csv` из [C++ Programming](https://huggingface.co/datasets/whning0513/PTADisc/blob/main/structured%20data/programming%20data/C%2B%2B_programming/response_log.csv) (4,19 ГБ) и [Python Programming](https://huggingface.co/datasets/whning0513/PTADisc/blob/main/structured%20data/programming%20data/Python_programming/response_log.csv) (9,34 ГБ). Курсы выбраны потому, что они участвуют в опубликованном межкурсовом эксперименте PTADisc. Доступ к репозиторию у вашего Hugging Face аккаунта должен быть открыт.

**Данные передаются по сети.** Скрипт не сохраняет исходные многогигабайтные CSV: он читает поток и хранит компактные сведения об отправках в SQLite. Полный проход всё равно передаст примерно 13,5 ГБ по сети и может занять много времени. Сначала запускается ограниченный пилот; отсутствие пересечения в пилоте не доказывает его отсутствие в полном наборе.

**Авторизация:** создайте read-токен Hugging Face и сохраните его в Colab Secrets под именем `HF_TOKEN` (значок ключа слева, включите доступ для этого ноутбука). Токен не выводится в ячейках и не записывается в результаты.\n"""),
    code("""import getpass
import os

try:
    from google.colab import userdata
    HF_TOKEN = userdata.get('HF_TOKEN')
except Exception:
    HF_TOKEN = os.environ.get('HF_TOKEN')
if not HF_TOKEN:
    HF_TOKEN = getpass.getpass('Hugging Face read token: ')
if not HF_TOKEN:
    raise RuntimeError('Нужен HF_TOKEN от аккаунта с доступом к PTADisc')
print('Токен получен; его значение не выводится.')
"""),
    markdown("""## 1. Код аудита

Ниже находится весь код, поэтому ноутбук не зависит от отдельного `.py` файла. CSV разбирается стандартным `csv.DictReader`, который корректно обрабатывает переносы строк внутри программного кода. Одна отправка может содержать много строк ответов. Общие `submission_id` исключаются из обоих курсов **до** подсчёта истории, чтобы не получить ложный межкурсовый эффект.\n"""),
    code(AUDIT_SOURCE),
    code("""from datetime import datetime, timezone
from pathlib import Path
from IPython.display import display
import pandas as pd

CPP_PATH = 'structured data/programming data/C++_programming/response_log.csv'
PYTHON_PATH = 'structured data/programming data/Python_programming/response_log.csv'
CPP_URL = hub_url(CPP_PATH)
PYTHON_URL = hub_url(PYTHON_PATH)

def show_result(result):
    print('Режим:', result['interpretation'])
    display(pd.DataFrame(result['course_counts']).T)
    display(pd.DataFrame([{
        'общие студенты в исходных файлах': result['users_seen_in_both_source_files'],
        'общие submission_id': result['submission_ids_seen_in_both_source_files'],
        'студенты с различными отправками в двух курсах': result['users_with_distinct_submissions_in_both_courses'],
        'противоречивые ID отправок внутри курса': result['inconsistent_submissions_within_course'],
    }]))
    display(pd.DataFrame([result['eligible_counts_before_first_attempt_filter']]).fillna(0))
    print('Пример:', result['example'])
"""),
    markdown("""## 2. Ограниченный пилот

По умолчанию читаются первые 100 000 строк каждого файла. Это проверка подключения, схемы и работы кода. Так как исходные файлы могут быть отсортированы по студентам, пилотная доля общих учеников **не является оценкой полного пересечения**.\n"""),
    code("""run_tag = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
pilot_db = Path(f'/content/ptadisc_pilot_{run_tag}.sqlite')
pilot_json = Path(f'/content/ptadisc_pilot_{run_tag}.json')

pilot = audit(
    CPP_URL, PYTHON_URL, 'C++_programming', 'Python_programming',
    pilot_db, pilot_json, token=HF_TOKEN, max_rows=100_000,
)
show_result(pilot)
print('Сводка сохранена:', pilot_json)
"""),
    markdown("""## 3. Полный потоковый проход

Когда пилот успешно завершится, установите `RUN_FULL = True` и выполните ячейку. Она прочитает оба файла целиком по сети, не сохраняя исходные CSV. SQLite и итоговый JSON будут лежать во временном хранилище Colab `/content`. Если среда Colab отключится, временные файлы могут исчезнуть; скачайте итоговый JSON после завершения. В таблице ниже считаются допустимые строки ответов до фильтрации повторной попытки одного задания. Итоговый датасет для модели потребует отдельной проверки первых попыток и метаданных заданий.\n"""),
    code("""RUN_FULL = False  # Поменяйте на True после успешного пилота.

if RUN_FULL:
    full_tag = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    full_db = Path(f'/content/ptadisc_full_{full_tag}.sqlite')
    full_json = Path(f'/content/ptadisc_full_{full_tag}.json')
    full = audit(
        CPP_URL, PYTHON_URL, 'C++_programming', 'Python_programming',
        full_db, full_json, token=HF_TOKEN, max_rows=None,
    )
    show_result(full)
    print('Итоговый JSON:', full_json)
else:
    print('Полный проход не запускался. Его результаты пока неизвестны.')
"""),
    markdown("""## Как читать результат

- `users_seen_in_both_source_files` — одинаковые ID студентов в двух папках; само по себе это ещё не доказывает два разных курса.
- `submission_ids_seen_in_both_source_files` — одинаковые отправки. Они удаляются из обоих направлений перед подсчётом историй.
- `users_with_distinct_submissions_in_both_courses` — студенты, у которых после удаления общих отправок остались разные события в обоих курсах.
- `submissions_after_20_prior_submissions_with_other_course` — целевые отправки после 20 более ранних отправок с хотя бы одной более ранней отправкой другого курса.
- `valid_rows_after_20_prior_submissions_with_other_course` — строки ответов в таких отправках со статусом `ACCEPTED`, `WRONG_ANSWER` или `PARTIAL_ACCEPTED`, **до** удаления повторных попыток одного задания.

Если полный проход покажет достаточную когорту, следующий ноутбук построит `user_id -> [(time, target, previous_events)]`, отберёт первые попытки и сравнит single-course против cross-course на одинаковых целях. Если когорты не будет, PTADisc в этом варианте исключается из RQ2. Для RQ1 нужны другие типы действий: в этих журналах только ответы и код программ.\n"""),
]

notebook = {
    "cells": cells,
    "metadata": {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}
target = HERE / "06_PTADisc_потоковый_аудит_двух_курсов.ipynb"
target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(target)
