"""
Tables 1 and 2 as HTML that pastes into Microsoft Word as real tables.

Open the file in a browser, select the legend and table, copy and paste into
Word (or open the .html in Word directly). Arial 10 pt, plain borders, numbers
right-aligned with thousands separators, bold totals; restyle in the journal
template. The legends are drafts.

Reads data/figures/table_1_folds.csv (table_1_folds.py) and
data/figures/table_2_validation.csv (table_2_validation.py). Writes
data/figures/table_1_training_word.html and table_2_validation_word.html.

Written with Claude (Anthropic, Claude Opus 5.5); reviewed by the author.

Usage:
    python scripts/tables_word.py
"""

import html
from pathlib import Path

import pandas as pd

FIG = Path(__file__).resolve().parent.parent / 'data' / 'figures'

STYLE = ("body{font-family:Arial;font-size:10pt} table{border-collapse:collapse} "
         "td,th{border:1px solid #000;padding:2px 6px;vertical-align:top} "
         "th{text-align:left} .n{text-align:right}")

LEGEND_1 = (
    "<b>Table 1.</b> Training clips per site and fold. Sites were assigned to five folds "
    "so that no site contributes to more than one fold. Clips are 2.5 s long. Ruddy "
    "Kingfisher clips are onset-aligned calls rated 1&ndash;3; species negatives are other "
    "species detected by BirdNET; context negatives are windows from the same recordings as "
    "the calls, at least 15 s from any Ruddy Kingfisher detection. The training folds trained "
    "the network weights; the tuning fold gave the held-out curves (Fig. 2) and the operating "
    "threshold. The test fold's clips were not used; the recordings annotated at its sites for "
    "the field evaluation are listed in Table 2.")

LEGEND_2 = (
    "<b>Table 2.</b> The 24 recordings annotated in full for the field evaluation, six per "
    "test-fold site. Recordings were drawn at random from April to August, 05:00&ndash;08:59, "
    "at most one per site and day: three per site with and three without a BirdNET Ruddy "
    "Kingfisher detection (confidence &ge; 0.8). BirdNET detections: number of such detections "
    "in the recording. Calls: annotated calls, with overlapping calls merged. Bouts: groups of "
    "calls separated by less than 60 s. Uncertain marks: sounds possibly from the target "
    "species; alarms near them were not scored. In total {minutes} min ({hours:.2f} h).")


def page(title, legend, head, rows):
    body = '\n'.join(rows)
    return (f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>{title}</title>'
            f'<style>{STYLE}</style></head><body>\n<p>{legend}</p>\n<table><tr>'
            + ''.join(f'<th>{h}</th>' for h in head) + f'</tr>\n{body}\n</table></body></html>')


def row(cells, bold=False, first_numeric=3):
    style = ' style="font-weight:bold"' if bold else ''
    return f'<tr{style}>' + ''.join(
        f'<td{" class=n" if i >= first_numeric else ""}>{html.escape(str(c))}</td>'
        for i, c in enumerate(cells)) + '</tr>'


def table_1():
    d = pd.read_csv(FIG / 'table_1_folds.csv', dtype=str).fillna('')
    role = {'train': 'Training', 'tune': 'Tuning', 'test': 'Test'}
    rows, last = [], None
    for _, r in d.iterrows():
        total = r.site in ('all', 'all training')
        site = {'all': 'Fold total', 'all training': 'All training folds'}.get(r.site, r.site)
        first = (r.fold, r.role) != last and not total
        last = (r.fold, r.role)
        rows.append(row([r.fold if first else '', role[r.role] if first else '', site]
                        + [f"{int(r[c]):,}" for c in ('kingfisher clips', 'species negatives',
                                                      'context negatives')], bold=total))
    head = ['Fold', 'Role', 'Site', 'Ruddy Kingfisher clips', 'Species negatives',
            'Context negatives']
    out = FIG / 'table_1_training_word.html'
    out.write_text(page('Table 1', LEGEND_1, head, rows), encoding='utf-8')
    print(f'wrote {out}')


def table_2():
    d = pd.read_csv(FIG / 'table_2_validation.csv')
    num = ['minutes', 'birdnet_detections', 'calls', 'bouts', 'uncertain']
    rows = []
    for site, g in d.groupby('site', sort=False):
        for k, (_, r) in enumerate(g.iterrows()):
            rows.append(row([site if k == 0 else '', r.date, r.start] + [r[c] for c in num]))
        rows.append(row(['', 'Site total', ''] + [g[c].sum() for c in num], bold=True))
    rows.append(row(['All sites', '', ''] + [d[c].sum() for c in num], bold=True))
    head = ['Site', 'Date', 'Start (local time)', 'Length (min)', 'BirdNET detections',
            'Calls', 'Bouts', 'Uncertain marks']
    legend = LEGEND_2.format(minutes=d.minutes.sum(), hours=d.minutes.sum() / 60)
    out = FIG / 'table_2_validation_word.html'
    out.write_text(page('Table 2', legend, head, rows), encoding='utf-8')
    print(f'wrote {out}')


if __name__ == '__main__':
    table_1()
    table_2()
