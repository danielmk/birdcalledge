"""
Table 2: the 24 recordings annotated in full for the field evaluation.

One row per recording: site, date, start time, length, the number of BirdNET
Ruddy Kingfisher detections (confidence >= 0.8) the selection stratified on
(choose_annotation_recordings.py, 'mixed': three per site with, three without),
annotated calls (overlapping marks merged, Annotation.call_periods), bouts
(calls less than 60 s apart, compare_birdnet_annotated.bouts) and uncertain
marks. Site totals and an overall total follow.

Writes data/figures/table_2_validation.csv; tables_word.py renders it for Word.

Written with Claude (Anthropic, Claude Opus 5.5); reviewed by the author.

Usage:
    python scripts/table_2_validation.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import compare_birdnet_annotated as cb
import evaluate_annotated as ev
from birdcalledge import annotation

OUT = ev.data_dir / 'figures' / 'table_2_validation.csv'
BOUT_GAP = 60.0


def main():
    queue = pd.read_csv(ev.data_dir / 'annotation_queue.csv').set_index('filename')
    rows = []
    for a in ev.recordings(ev.data_dir / 'annotations'):
        site, when = annotation.parse_filename(a.filename)
        calls = np.array(a.call_periods()).reshape(-1, 2)
        rows.append({'site': site, 'recording': a.filename,
                     'date': when.strftime('%d %b %Y'), 'start': when.strftime('%H:%M'),
                     'minutes': round(a.examined_seconds / 60),
                     'birdnet_detections': int(queue.loc[a.filename, 'birdnet_target_detections']),
                     'calls': len(calls),
                     'bouts': len(np.unique(cb.bouts(calls, BOUT_GAP))) if len(calls) else 0,
                     'uncertain': sum(e['label'] == 'uncertain' for e in a.events)})
    d = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT, index=False)
    num = ['minutes', 'birdnet_detections', 'calls', 'bouts', 'uncertain']
    print(d.to_string(index=False))
    print(d.groupby('site')[num].sum().to_string())
    print('all:', d[num].sum().to_dict(), f"= {d.minutes.sum() / 60:.2f} h")
    print(f"recordings with calls: {(d.calls > 0).sum()} of {len(d)}; without a BirdNET "
          f"detection but with calls: {((d.birdnet_detections == 0) & (d.calls > 0)).sum()} "
          f"of {(d.birdnet_detections == 0).sum()}")
    print(f"wrote {OUT}")


if __name__ == '__main__':
    main()
