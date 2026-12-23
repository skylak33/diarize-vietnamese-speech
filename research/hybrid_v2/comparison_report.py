"""Self-contained local comparison by corpus and scoring collar."""
from base64 import b64encode
from collections import defaultdict
from hashlib import sha256
from html import escape
from math import isclose, isfinite
from pathlib import Path


_CSS = """
*{box-sizing:border-box}
:root{--ink:#172e42;--mute:#52687b;--line:#dce4ec;--teal:#086960;--bg:#f4f7fa}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 "Segoe UI",Arial,sans-serif;
 font-variant-numeric:tabular-nums}
main{width:min(1140px,94%);margin:32px auto}
header,form,.head,.legend,.stats,.parts{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.head{justify-content:space-between}
header{margin-bottom:20px}
h1,h2,p{margin:0}
h1{font-size:clamp(23px,3vw,32px);line-height:1.26;letter-spacing:-.7px}
h2{font-size:19px;letter-spacing:-.3px}
p,small,legend,label,footer{font-size:14px;color:var(--mute)}
header p{margin-top:5px}
fieldset{padding:0;border:0;margin:0}
legend{padding:0}
select,.choice{font:inherit;color:var(--ink);background:white;border:1px solid #bdcbd7;
 border-radius:8px;display:block;padding:8px 12px;min-height:40px;margin-top:3px}
select{max-width:min(310px,88vw)}
.choice{display:flex;align-items:center;gap:12px}
.choice label{display:flex;align-items:center;gap:5px;color:var(--ink);cursor:pointer}
input{margin:0;accent-color:var(--teal)}
.stats{padding:15px 22px;gap:10px 32px;background:#18364b;color:white;border-radius:12px}
.stats h2{flex:1;overflow-wrap:anywhere;min-width:145px;font-size:17px}
.stats span{font-size:13px;color:#c8dfe8}
.stats b{display:block;color:white;font-size:17px;font-weight:600}
section{margin:16px 0;padding:20px 24px;border:1px solid var(--line);border-radius:12px;background:white}
section p{margin-top:8px}
.legend,.parts{font-size:13px;color:var(--mute);gap:8px 18px}
.legend i,.parts i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px}
.miss{background:#497bc6}.fa{background:#e99735}.speaker_error{background:#bc5471}
.bar{display:flex;height:18px;border-radius:4px;overflow:hidden;background:#edf2f7}
.parts{margin-top:5px}.parts span{min-width:62px}
.chart{margin-top:16px}
.row{display:grid;grid-template-columns:minmax(155px,26%) minmax(0,1fr) 92px;
 align-items:center;gap:16px;border-top:1px solid var(--line);padding:11px 0}
.name{font-weight:600;overflow-wrap:anywhere}
.tag{color:var(--teal);font-size:13px;display:block;font-weight:500}
.value{text-align:right;font-size:20px;font-weight:650}
.scroll{overflow:auto}
table{width:100%;border-collapse:collapse;text-align:right;font-size:14px;margin-top:12px}
td,th{padding:11px 12px;white-space:nowrap;border-bottom:1px solid var(--line)}
th{font-weight:600}
thead th{background:var(--bg);color:var(--mute);font-size:13px}
th:first-child{text-align:left}
tbody tr:hover{background:#f4faf9}
td:nth-child(2){font-weight:600;color:var(--teal)}
.warn{border-left:4px solid #e99735}
footer{padding:2px 6px}
@media(max-width:720px){
 main{margin:18px auto}
 .stats h2{flex-basis:100%}
 section{padding:14px}
 .row{grid-template-columns:minmax(0,1fr) auto;gap:6px}
 .plot{grid-row:2;grid-column:span 2}
 .parts{gap:4px 10px}
 .value{font-size:17px}
}
@media print{
 body,section{background:white}
 main{width:100%;margin:0}
 form{display:none}
 section,.row,tr{break-inside:avoid}
 .stats,.bar,i{print-color-adjust:exact;-webkit-print-color-adjust:exact}
 table,thead th{font-size:10px}
 th,td{padding:5px}
 .scroll{overflow:visible}
}
"""

# No user input in executable content. All panels remain readable without JavaScript.
_SCRIPT = """const form = document.querySelector("form");
function showPanel() {
  const corpus = form.elements.corpus.value;
  const collar = form.elements.collar.value;
  for (const panel of document.querySelectorAll("article")) {
    panel.hidden = panel.dataset.corpus !== corpus || panel.dataset.collar !== collar;
  }
}
form.addEventListener("change", showPanel);
form.addEventListener("submit", event => event.preventDefault());
showPanel();
form.hidden = false;"""


def _number(value, scale=1, digits=3, signed=False):
    if value is None:
        return "—"
    value = round(float(value) * scale, digits)
    if not isfinite(value):
        raise ValueError("Non-finite report metric")
    prefix = "+" if signed and value > 0 else ""
    return prefix + f"{value or 0:.{digits}f}".replace(".", ",").replace("-", "−")


def _difference(value):
    return _number(value, scale=100, signed=True)


def _table(headers, rows):
    head = "".join(f'<th scope="col">{h}</th>' for h in headers)
    body = "".join(f'<tr><th scope="row">{name}</th>' + "".join(f"<td>{x}</td>" for x in cells)
                   + "</tr>" for name, *cells in rows)
    return (f'<div class="scroll" tabindex="0"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


def _matched(rows, pairs):
    """Only show cross-system statistics when the entire scored support is paired."""
    if len(rows) == 1:
        return not pairs
    if not pairs or len(pairs) != len(rows) - 1:
        return False
    baseline = pairs[0]["baseline"]
    if {p["system"] for p in pairs} != rows.keys() - {baseline} or baseline not in rows:
        return False
    first = rows[baseline]
    for pair in pairs:
        other = rows[pair["system"]]
        if (pair["baseline"] != baseline or
                not first["n"] == other["n"] == pair["n_shared"] == pair["n_baseline"] == pair["n_candidate"]
                or first["n_groups"] != other["n_groups"] or pair["n_groups"] != first["n_groups"]):
            return False
        for field in ("duration", "ref_s", "scored_s", "uem_s", "overlap_ref_s"):
            if not isclose(first[field], other[field], abs_tol=1e-7):
                return False
    return True


def _panel(title, rows, pairs, names):
    if not rows:
        return f'<section><h2>{title}</h2><p>Для выбранных условий нет результатов.</p></section>'
    if not _matched(rows, pairs):
        return (f'<section class="warn"><h2>{title}</h2>'
                '<p>Совпадение всех записей и условий оценки не подтверждено. '
                'Сводное сравнение для этого набора скрыто.</p></section>')

    base = pairs[0]["baseline"] if pairs else None
    labels = {key: escape(str(names.get(key, key))) for key in rows}
    keys = sorted(rows, key=lambda key: (key != base, labels[key]))
    first = rows[keys[0]]
    stats = (("Записей", int(first["n"])), ("Групп источников", int(first["n_groups"])),
             ("Аудио, мин", _number(first["duration"] / 60, digits=1)),
             ("Дикторо-секунды", _number(first["ref_s"], digits=2)))
    parts = (("miss", "Пропуск"), ("fa", "Ложная тревога"), ("speaker_error", "Ошибка диктора"))

    def legend(field, text):
        return f'<span><i class="{field}"></i>{text}</span>'

    lines = [f'<div class="stats"><h2>{title}</h2>',
             *(f"<span>{name}<b>{value}</b></span>" for name, value in stats),
             '</div><section><div class="head"><h2>Компоненты Micro DER</h2><div class="legend">',
             *(legend(key, label) for key, label in parts), '</div></div><div class="chart">']
    scale = max(row["micro_der"] or 0 for row in rows.values()) or 1
    for key in keys:
        row = rows[key]
        bars, values = [], []
        for field, label in parts:
            fraction = row[field]
            value = _number(fraction, 100)
            width = 100 * (fraction or 0) / scale
            bars.append(f'<i class="{field}" style="width:{width:.6f}%"></i>')
            values.append(legend(field, f'<span aria-label="{label}">{value}</span>'))
        tag = '<span class="tag">Опорная система</span>' if key == base else ""
        der = _number(row["micro_der"], 100) + ("%" if row["micro_der"] is not None else "")
        lines.append(f'<div class="row"><div class="name">{labels[key]}{tag}</div>'
                     f'<div class="plot"><div class="bar" aria-hidden="true">{"".join(bars)}</div>'
                     f'<div class="parts">{"".join(values)}</div></div><div class="value">{der}</div></div>')
    lines.append('</div><p>Доли ошибок указаны в процентах от эталонного времени дикторов. '
                 'Шкала общая для выбранного набора. Сумма округлённых долей может отличаться от DER.</p></section>')
    if pairs:
        comparisons = []
        for p in sorted(pairs, key=lambda p: labels[p["system"]]):
            ci = "—" if p["ci_low"] is None or p["ci_high"] is None else (
                f'[{_difference(p["ci_low"])} … {_difference(p["ci_high"])}]')
            comparisons.append((labels[p["system"]], _difference(p["delta"]), ci,
                                int(p["improved"]), int(p["degraded"]), int(p["tied"])))
        lines.extend(('<section><h2>Парное сравнение</h2>',
                      f'<p>Из DER каждой системы вычтен DER «{labels[base]}». '
                      'Положительная разность означает больше ошибок. '
                      'В последних трёх столбцах указано число записей с определённым DER.</p>',
                      _table(("Система", "Δ DER, п. п.", "95% интервал, п. п.", "Ниже", "Выше", "Равно"),
                             comparisons),
                      '<p>Интервалы рассчитаны парным бутстрэпом по группам источников. '
                      'При числе групп меньше восьми интервал не приводится.</p></section>'))
    fields = ("micro_der", "macro_der", "jer", "count_accuracy", "count_mae", "overlap_f1", "rtf")
    lines.extend(('<section><h2>Метрики систем</h2>',
                  _table(("Система", "Micro DER, %", "Macro DER, %", "JER, %", "Точность K, %",
                          "MAE K", "F1 перекрытий, %", "RTF"),
                         [(labels[key], *(_number(rows[key].get(f), 1 if f in ("rtf", "count_mae") else 100)
                                          for f in fields)) for key in keys]),
                  '<p>Macro DER даёт корпусам одинаковый вес. K — число дикторов. '
                  'RTF — отношение времени обработки к длительности аудио.</p></section>'))
    region_fields = ("overlap_der", "nonoverlap_der", "overlap_precision", "overlap_recall", "overlap_f1")
    if any(rows[k].get("overlap_ref_s") for k in keys):
        lines.extend(('<section><h2>Одновременная речь</h2>',
                      '<p>Ошибки на участках перекрытия и вне их рассчитаны с единым '
                      'сопоставлением голосов для всей записи. Полнота и точность относятся '
                      'к обнаружению перекрытий. Прочерк означает отсутствие знаменателя.</p>',
                      _table(("Система", "DER на перекрытиях, %", "DER вне перекрытий, %",
                              "Точность, %", "Полнота, %", "F1, %"),
                             [(labels[k], *(_number(rows[k].get(f), 100) for f in region_fields))
                              for k in keys]), '</section>'))
    return "".join(lines)


def write_report(output: Path, aggregate: list[dict], paired: list[dict],
                 names: dict[str, str], profile: str):
    """Write a standalone HTML file. Only display labels and aggregate statistics leave Python."""
    if not aggregate:
        raise ValueError("No metrics for report")
    groups, pairs = defaultdict(dict), defaultdict(list)
    for row in aggregate:
        key = row["corpus"], row["collar"]
        if row["system"] in groups[key]:
            raise ValueError("Duplicate system in aggregate")
        groups[key][row["system"]] = row
    for row in paired:
        pairs[row["corpus"], row["collar"]].append(row)
    corpora = sorted({c for c, _ in groups}, key=lambda c: (c != "ALL", c))
    collars = sorted({c for _, c in groups}, reverse=True)
    titles = [escape(c if c != "ALL" else "Все корпуса") for c in corpora]
    times = [_number(c, digits=2).rstrip("0").rstrip(",") + " с" for c in collars]
    options = "".join(f'<option value="{i}">{t}</option>' for i, t in enumerate(titles))
    radios = "".join(f'<label><input type="radio" name="collar" value="{j}"'
                     f'{" checked" if j == 0 else ""}>{t}</label>' for j, t in enumerate(times))
    panels = []
    for i, corpus in enumerate(corpora):
        for j, collar in enumerate(collars):
            key = corpus, collar
            body = _panel(f'{titles[i]} · collar {times[j]}', groups[key], pairs[key], names)
            panels.append(f'<article data-corpus="{i}" data-collar="{j}">{body}</article>')
    digest = b64encode(sha256(_SCRIPT.encode()).digest()).decode()
    page = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-{digest}'; form-action 'none'; base-uri 'none'">
<title>Сравнение систем диаризации</title><style>{_CSS}form[hidden]{{display:none}}</style></head>
<body><main><header><div><h1>Сравнение систем диаризации</h1><p>{escape(profile)}</p></div>
<form hidden><label>Корпус<select name="corpus">{options}</select></label>
<fieldset><legend>Collar</legend><div class="choice">{radios}</div></fieldset></form></header>
<div aria-live="polite">{"".join(panels)}</div>
<footer>Collar — полная ширина исключаемого интервала вокруг каждой эталонной границы. Перекрытия учитываются.
Прочерк означает отсутствие оценки.</footer></main><script>{_SCRIPT}</script></body></html>"""
    (output / "report.html").write_bytes(page.encode("utf-8"))
