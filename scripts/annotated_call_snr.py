"""
Signal-to-noise ratio of every annotated call in the field evaluation set.

Each merged call stretch (Annotation.call_periods, the unit the detectors are
scored on) gets the SNR the training clips carry, birdcalledge.data.call_snr_db:
the 95th percentile of the 1.2-2.5 kHz envelope (rectified, 20 ms smoothing)
during the call against the median envelope over the second before it. The
call is cut out of the recording with that second in front, exactly as a
training clip holds one second before its onset, so the two numbers are on the
same scale. Calls that start within the first second of a recording have no
second in front and get NaN.

A second, looser number is kept for reference: the call's envelope peak over
the whole recording's median (annotation.CallEnvelope.snr), the one the
annotation tool shows. Only snr_db enters the paper (figures 3b and 4).

This replaces data/evaluation/annotated_v14_2500_call_snr.csv, which was made by
an unsaved scratch script (2026-12-03) with the same computation; its "v14" was
only the model whose readout peaks it also listed. The rerun reproduces its
snr_ds column exactly (checked when this script was added).

Writes data/evaluation/annotated_call_snr.csv:
    file, site, call, t_start, t_stop, snr_db, snr_envelope_db

Usage:
    python scripts/annotated_call_snr.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from birdcalledge import annotation, data
import evaluate_annotated as ev
import field_continuous

OUT = ev.out_dir / 'annotated_call_snr.csv'


def call_snr(filename, calls, time_pre=1.0):
    """snr_db and snr_envelope_db for each (t_start, t_stop) in calls."""
    x, sr = sf.read(str(field_continuous.recording_path(filename)), dtype='float32',
                    always_2d=True)
    x = x.mean(axis=1)
    env = annotation.CallEnvelope(x, sr)
    rows = []
    for t0, t1 in calls:
        i0 = int((t0 - time_pre) * sr)
        s = (data.call_snr_db(x[i0:int((t1 + 0.1) * sr)], sr, t1 - t0, time_pre)
             if i0 >= 0 else np.nan)
        rows.append((s, env.snr(t0, t1)))

    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=OUT)
    args = p.parse_args()

    rows = []
    for a in ev.recordings(ev.data_dir / 'annotations'):
        calls = a.call_periods()
        for k, ((t0, t1), (s, s_env)) in enumerate(zip(calls, call_snr(a.filename, calls))):
            rows.append({'file': a.filename, 'site': a.filename.split('_')[0], 'call': k,
                         't_start': t0, 't_stop': t1, 'snr_db': s, 'snr_envelope_db': s_env})
        print(f"{a.filename}: {len(calls)} calls", flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(d)} calls, {d.snr_db.isna().sum()} without SNR "
          f"(start within the first second), median {d.snr_db.median():.1f} dB, "
          f"{(d.snr_db >= 21).sum()} at >= 21 dB")


if __name__ == '__main__':
    main()
