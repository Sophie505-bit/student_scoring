"""Write a readable SVG of validation log loss by epoch."""
import csv
import sys
from pathlib import Path


def run(folder):
    folder = Path(folder)
    with (folder / "validation.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    series = {model: sorted(
        [(int(r["epoch"]), float(r["validation_logloss"])) for r in rows if r["model"] == model]
    ) for model in ("gru", "perseus_bert")}
    width, height = 900, 520
    left, top, right, bottom = 90, 60, 35, 90
    lo, hi = 0.59, 0.66
    def x(epoch):
        return left + (epoch - 1) / 29 * (width - left - right)
    def y(value):
        return top + (hi - value) / (hi - lo) * (height - top - bottom)
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                '<rect width="100%" height="100%" fill="white"/>',
                '<text x="450" y="33" text-anchor="middle" font-family="Arial" font-size="21" font-weight="bold">EdNet: качество на валидации по эпохам</text>']
    for value in (0.59, 0.60, 0.61, 0.62, 0.63, 0.64, 0.65, 0.66):
        yy = y(value)
        elements += [f'<line x1="{left}" y1="{yy:.1f}" x2="{width-right}" y2="{yy:.1f}" stroke="#e5e7eb"/>',
                     f'<text x="{left-10}" y="{yy+5:.1f}" text-anchor="end" font-family="Arial" font-size="14">{value:.2f}</text>']
    for epoch in (1, 5, 10, 15, 20, 25, 30):
        xx = x(epoch)
        elements += [f'<line x1="{xx:.1f}" y1="{top}" x2="{xx:.1f}" y2="{height-bottom}" stroke="#f1f5f9"/>',
                     f'<text x="{xx:.1f}" y="{height-bottom+24}" text-anchor="middle" font-family="Arial" font-size="14">{epoch}</text>']
    elements += [f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#111827" stroke-width="2"/>',
                 f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#111827" stroke-width="2"/>',
                 f'<text x="450" y="{height-23}" text-anchor="middle" font-family="Arial" font-size="15">Эпоха обучения</text>',
                 f'<text x="25" y="245" transform="rotate(-90 25 245)" text-anchor="middle" font-family="Arial" font-size="15">Log loss (меньше лучше)</text>']
    for model, color, label in (("gru", "#2563eb", "GRU"), ("perseus_bert", "#ea580c", "Perseus BERT")):
        points = " ".join(f"{x(epoch):.1f},{y(value):.1f}" for epoch, value in series[model])
        elements.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
        best = min(series[model], key=lambda v: v[1])
        elements.append(f'<circle cx="{x(best[0]):.1f}" cy="{y(best[1]):.1f}" r="6" fill="{color}"/>')
        elements.append(f'<text x="{x(best[0])+10:.1f}" y="{y(best[1])-10:.1f}" font-family="Arial" font-size="13" fill="{color}">эпоха {best[0]}</text>')
    elements += ['<line x1="290" y1="56" x2="325" y2="56" stroke="#2563eb" stroke-width="3"/>',
                 '<text x="332" y="61" font-family="Arial" font-size="14">GRU</text>',
                 '<line x1="430" y1="56" x2="465" y2="56" stroke="#ea580c" stroke-width="3"/>',
                 '<text x="472" y="61" font-family="Arial" font-size="14">Perseus BERT</text>',
                 '</svg>']
    (folder / "validation_curve.svg").write_text("\n".join(elements), encoding="utf-8")
    print(folder / "validation_curve.svg")

if __name__ == "__main__":
    run(sys.argv[1])

