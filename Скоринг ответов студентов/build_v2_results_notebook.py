"""Build a self-contained Colab notebook from checked V2 result tables.

Run after EdNet joint audit and MoocRadar GRU joint audit finish. The notebook
embeds summary CSVs, so tables and plots do not require Drive access.
"""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "Итоги исследования V2 — таблицы и графики.ipynb"


def markdown(content):
    return {"cell_type": "markdown", "metadata": {}, "source": content.splitlines(True)}


def code(content):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": content.splitlines(True)}


def embed(relative):
    path = ROOT / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    return repr(path.read_text(encoding="utf-8-sig"))


def run():
    baseline = embed("Результаты публичных бейзлайнов V2/summary.csv")
    ednet_metrics = embed("Результаты EdNet V2/Совместный аудит/metrics.csv")
    ednet_contrasts = embed("Результаты EdNet V2/Совместный аудит/contrasts.csv")
    mooc_course = embed("Результаты MOOCCubeX V2/Курсы/course_metrics.csv")
    mooc_summary = embed("Результаты MOOCCubeX V2/Курсы/summary.json")
    radar = embed("Результаты MoocRadar V2/GRU валидация/paired_contrasts.csv")
    cells = [
        markdown("# Скоринг правильности ответа: результаты V2\n\n"
                 "Сравниваем вероятность верного ответа студента на следующее задание. "
                 "В каждой таблице и на каждом графике указана метрика log loss: меньшее значение соответствует более точному прогнозу вероятности.\n"),
        code("import io, json\nimport pandas as pd\nimport matplotlib.pyplot as plt\n"
             "pd.set_option('display.max_columns', 30)\n"),
        markdown("## Пять простых моделей на трёх датасетах\n\n"
                 "Студенты разделены на обучение и тест. Датасеты отличаются по базовой доле правильных ответов, "
                 "поэтому у каждого своя шкала графика. Это сравнение пока ничего не говорит о превосходстве над нейросетями.\n"),
        code(f"baseline = pd.read_csv(io.StringIO({baseline}))\n"
             "display(baseline.pivot(index='dataset', columns='model', values='logloss').round(5))\n"
             "fig, axes = plt.subplots(1, 3, figsize=(15, 4))\n"
             "order = ['global', 'item', 'histogram', 'gaussian_nb', 'logistic']\n"
             "for ax, (dataset, rows) in zip(axes, baseline.groupby('dataset')):\n"
             "    rows = rows.set_index('model').loc[order]\n"
             "    ax.plot(range(len(order)), rows.logloss, marker='o')\n"
             "    ax.set_xticks(range(len(order)), order, rotation=50, ha='right')\n"
             "    ax.set_title(dataset)\n"
             "    ax.set_ylabel('Log loss, меньше лучше')\n"
             "    ax.grid(alpha=.3)\n"
             "plt.tight_layout(); plt.show()\n"),
        markdown("## EdNet: разные действия и архитектуры\n\n"
                 "`submit_only` использует прежние отправки, `heterogeneous` — несколько типов событий. "
                 "`heterogeneous_no_item` убирает точный ID объекта. `gru` и `perseus_bert` получают одинаковый "
                 "объединённый поток. Здесь использован BERT-модуль истории из Perseus, **не вся система Perseus**.\n"),
        code(f"ednet = pd.read_csv(io.StringIO({ednet_metrics}))\n"
             f"ednet_pairs = pd.read_csv(io.StringIO({ednet_contrasts}))\n"
             "display(ednet.pivot(index='model', columns='seed', values='logloss').round(5))\n"
             "display(ednet_pairs[['seed','left','right','delta_logloss','bootstrap_low','bootstrap_high']].round(5))\n"
             "fig, ax = plt.subplots(figsize=(11, 5))\n"
             "for seed, rows in ednet.groupby('seed'):\n"
             "    ax.plot(rows.model, rows.logloss, marker='o', label=f'seed {seed}')\n"
             "ax.set_ylabel('Log loss, меньше лучше'); ax.grid(alpha=.3)\n"
             "ax.tick_params(axis='x', labelrotation=50); ax.legend(); plt.tight_layout(); plt.show()\n"),
        markdown("## MOOCCubeX: 12 курсов\n\n"
                 "Для вывода о ранжировании внутри курса смотрите AUC по каждому курсу и macro-AUC. "
                 "Pooled AUC объединяет курсы с разными уровнями сложности и может быть обманчивым.\n"),
        code(f"courses = pd.read_csv(io.StringIO({mooc_course}))\n"
             f"mooc_summary = json.loads({mooc_summary})\n"
             "display(courses.head(12))\n"
             "print('Macro-AUC:', {k: round(v['macro_auc'], 4) for k, v in mooc_summary['models'].items()})\n"
             "fig, ax = plt.subplots(figsize=(12, 4))\n"
             "for model, rows in courses.groupby('model'):\n"
             "    ax.plot(rows.course_id, rows.auc, marker='o', label=model)\n"
             "ax.set_ylabel('AUC внутри курса'); ax.grid(alpha=.3); ax.legend()\n"
             "ax.tick_params(axis='x', labelrotation=60); plt.tight_layout(); plt.show()\n"),
        markdown("## MoocRadar: свой курс и все курсы\n\n"
                 "Разница log loss берётся на одинаковых тестовых ответах. Если интервал включает ноль, "
                 "устойчивого преимущества на этом разбиении не обнаружено.\n"),
        code(f"radar = pd.read_csv(io.StringIO({radar}))\n"
             "display(radar.round(5))\n"
             "fig, ax = plt.subplots(figsize=(8, 4))\n"
             "for (left, right), rows in radar.groupby(['left', 'right']):\n"
             "    if (left, right) not in [('gru_all_ensemble','gru_same_ensemble'), ('summary_all_p','summary_same_p')]:\n"
             "        continue\n"
             "    ax.plot(rows.seed, rows.delta_logloss, marker='o', label=f'{left} − {right}')\n"
             "ax.axhline(0, color='black', linewidth=1); ax.grid(alpha=.3)\n"
             "ax.set_xticks(sorted(radar.seed.unique()))\n"
             "ax.set_ylabel('Разница log loss: ниже нуля лучше')\n"
             "ax.legend(); plt.tight_layout(); plt.show()\n"),
        markdown("## Что означает общий результат\n\n"
                 "Наборы дополняют друг друга: EdNet содержит много типов действий, но не несколько курсов; "
                 "MoocRadar содержит курсы, но в этой модели в основном ответы; MOOCCubeX сочетает курсы с видео "
                 "и ответами, но пересечение событий ограничено. Все основные прогнозы относятся к бинарной "
                 "правильности ответа. Перенос на собственные данные и другие ML-задачи пока не проверен.\n"),
    ]
    notebook = {"nbformat": 4, "nbformat_minor": 5,
                "metadata": {"colab": {"name": OUTPUT.name},
                             "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                "cells": cells}
    OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(OUTPUT, "cells", len(cells))


if __name__ == "__main__":
    run()
