#!/usr/bin/env bash
# Play every annotated recording to the dev kit in real time, one
# xylo_realtime.py session each, then report on all of them.
#
#   bash scripts/xylo_realtime_all.sh --spl-cal 89 [--gain 0] [--run NAME] \
#        [--note "..."] [--output-device SINK]
#
# Sessions are written to data/xylo/<run>_<recording>.npz (run defaults to
# field_g<gain>, e.g. field_g+0), so a run never mixes with earlier tests.
# Run it again with the same arguments to resume: a recording whose session
# played to the end is skipped; one that was cut short or failed is played
# again from the start. A failed session does not stop the rest. Ctrl-C stops
# the whole run (the session in progress keeps what it recorded and is
# repeated next time).
#
# At the end the report of all sessions is written to
# data/xylo/<run>_report.txt. About 11 min per recording, 2.8 h of audio:
# about 3.5 h for all 24.
set -u

SPL_CAL=""; GAIN=0; RUN=""; NOTE=""; DEVICE=()
while [ $# -gt 0 ]; do
    case "$1" in
        --spl-cal) SPL_CAL="$2"; shift 2 ;;
        --gain) GAIN="$2"; shift 2 ;;
        --run) RUN="$2"; shift 2 ;;
        --note) NOTE="$2"; shift 2 ;;
        --output-device) DEVICE=(--output-device "$2"); shift 2 ;;
        *) echo "unknown argument $1"; exit 2 ;;
    esac
done
if [ -z "$SPL_CAL" ]; then
    echo "give --spl-cal: the meter's reading for play_level.py's calibration noise"; exit 2
fi
GAIN_TAG=$(python -c "print(f'{float(\"$GAIN\"):+g}')")
RUN=${RUN:-field_g$GAIN_TAG}

cd "$(dirname "$0")/.."
OUT=data/xylo
mkdir -p "$OUT"
LOG="$OUT/${RUN}_log.txt"

# the annotated recordings, in the order of the evaluation
mapfile -t FILES < <(python -W ignore -c "
import sys; sys.path[:0] = ['scripts']
import evaluate_annotated as ev
for a in ev.recordings(ev.data_dir / 'annotations'):
    print(a.filename)
" 2>/dev/null)
if [ ${#FILES[@]} -eq 0 ]; then echo "found no annotated recordings"; exit 1; fi

complete() {   # did this session play its recording to the end?
    python -W ignore - "$1" <<'EOF' 2>/dev/null
import json, sys, numpy as np
d = np.load(sys.argv[1], allow_pickle=True)
m = json.loads(str(d['meta']))
ev = m.get('events', {})
ok = ('play_end' in ev and 'play_error' not in ev
      and len(d['step']) * m['dt'] >= m['play']['length_s'] + m['play']['lead_s'] - 1)
sys.exit(0 if ok else 1)
EOF
}

trap 'echo; echo "stopped by hand; run the same command again to resume" | tee -a "$LOG"; exit 130' INT

echo "$(date '+%F %T') run $RUN: ${#FILES[@]} recordings, gain $GAIN dB, spl-cal $SPL_CAL" | tee -a "$LOG"
failed=()
for i in "${!FILES[@]}"; do
    f=${FILES[$i]}
    tag="${RUN}_${f%.flac}"
    n="[$((i + 1))/${#FILES[@]}]"
    if [ -f "$OUT/$tag.npz" ] && complete "$OUT/$tag.npz"; then
        echo "$n $f: done before, skipped" | tee -a "$LOG"
        continue
    fi
    echo "$(date '+%F %T') $n $f" | tee -a "$LOG"
    python -W ignore scripts/xylo_realtime.py --play "$f" --gain "$GAIN" --spl-cal "$SPL_CAL" \
        --tag "$tag" --note "$NOTE" "${DEVICE[@]}" 2>&1 | tee -a "$LOG"
    if [ -f "$OUT/$tag.npz" ] && complete "$OUT/$tag.npz"; then
        echo "$n $f: complete" | tee -a "$LOG"
    else
        echo "$n $f: INCOMPLETE OR FAILED; run the same command again to repeat it" | tee -a "$LOG"
        failed+=("$f")
    fi
done

echo "$(date '+%F %T') sessions finished; ${#failed[@]} incomplete: ${failed[*]:-none}" | tee -a "$LOG"
python -W ignore scripts/xylo_realtime.py --report "$OUT/${RUN}"_*.npz 2>&1 | tee "$OUT/${RUN}_report.txt"
echo "report: $OUT/${RUN}_report.txt; log: $LOG"
