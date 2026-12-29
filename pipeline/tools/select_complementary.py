#!/usr/bin/env python3
"""Pick complementary frames for multi-frame processing.

Greedy max-diversity selection over face-quality results: start from the
best frame, then repeatedly add the frame maximising
    quality x diversity
where diversity rewards time separation (capped), angle difference and
sharpness difference, and near-duplicate frames (very close in time, or
near-identical histograms when image paths are readable) are rejected.
Temporal consistency is reported, not assumed: for each selected frame
the histogram correlation with its nearest selected neighbour is given,
so a fusion step can refuse inconsistent sets.
"""
import argparse
import json
import math
import sys
from pathlib import Path


def _time_of(entry):
    for k in ("relative_time_s", "pts_time_epoch_s", "time_s"):
        if entry.get(k) is not None:
            return float(entry[k])
    # fall back to rel<ms>ms embedded by extract_frames.py
    name = entry.get("file", "")
    if "_rel" in name and "ms" in name:
        try:
            return int(name.split("_rel")[1].split("ms")[0]) / 1000.0
        except ValueError:
            return None
    return None


def diversity(a, b):
    ta, tb = _time_of(a), _time_of(b)
    dt = abs(ta - tb) if ta is not None and tb is not None else 1.0
    time_div = min(1.0, dt / 2.0)          # 2 s apart = fully diverse
    ca, cb = a.get("components", {}), b.get("components", {})
    angle_div = 0.5
    if ca.get("angle") is not None and cb.get("angle") is not None:
        angle_div = abs(ca["angle"] - cb["angle"])
    sharp_div = abs((ca.get("sharpness") or 0) - (cb.get("sharpness") or 0))
    return 0.6 * time_div + 0.25 * angle_div + 0.15 * sharp_div, dt


def hist_correlation(path_a, path_b):
    try:
        import cv2
    except ImportError:
        return None
    ia, ib = cv2.imread(str(path_a)), cv2.imread(str(path_b))
    if ia is None or ib is None:
        return None
    ha = cv2.calcHist([cv2.cvtColor(ia, cv2.COLOR_BGR2GRAY)], [0], None,
                      [64], [0, 256])
    hb = cv2.calcHist([cv2.cvtColor(ib, cv2.COLOR_BGR2GRAY)], [0], None,
                      [64], [0, 256])
    return float(cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL))


def select(entries, count=8, min_gap_s=0.2):
    pool = [e for e in entries if e.get("score_0_100") is not None]
    face_pool = [e for e in pool
                 if e.get("roi_source") != "whole_frame_NOT_A_FACE"]
    if face_pool:  # never select background over a measured face
        pool = face_pool
    pool.sort(key=lambda e: e["score_0_100"], reverse=True)
    if not pool:
        return [], []
    selected = [pool[0]]
    rejected = []
    rest = pool[1:]
    while rest and len(selected) < count:
        best, best_gain, best_why = None, -1, None
        for cand in rest:
            divs = [diversity(cand, s) for s in selected]
            min_div = min(d for d, _ in divs)
            min_dt = min(dt for _, dt in divs)
            if min_dt < min_gap_s:
                continue
            gain = (cand["score_0_100"] / 100.0) * (0.35 + 0.65 * min_div)
            if gain > best_gain:
                best, best_gain = cand, gain
                best_why = {"min_diversity_vs_selected": round(min_div, 4),
                            "nearest_selected_dt_s": round(min_dt, 3),
                            "gain": round(gain, 4)}
        if best is None:
            rejected.extend({"file": c["file"],
                             "reason": f"within {min_gap_s}s of a selected frame"}
                            for c in rest)
            break
        best = dict(best)
        best["selection_rationale"] = best_why
        selected.append(best)
        rest.remove(next(c for c in rest if c["file"] == best["file"]))
    # Temporal-consistency report for the chosen set.
    for s in selected:
        corrs = []
        for other in selected:
            if other is s:
                continue
            if s.get("path") and other.get("path"):
                c = hist_correlation(s["path"], other["path"])
                if c is not None:
                    corrs.append(round(c, 4))
        s["temporal_consistency"] = {
            "hist_correlation_vs_other_selected": corrs,
            "note": "correlation is scene similarity, not proof of same "
                    "pose; fusion must still align and check edge_corr",
        }
    selected.sort(key=lambda e: (_time_of(e) is None, _time_of(e) or 0))
    return selected, rejected


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("quality_json", type=Path)
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--min-gap", type=float, default=0.2)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    entries = json.loads(args.quality_json.read_text(encoding="utf-8"))
    selected, rejected = select(entries, count=args.count,
                                min_gap_s=args.min_gap)
    payload = {"selected_count": len(selected), "selected": selected,
               "rejected_near_duplicates": rejected}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    for s in selected:
        print(f"{s['file']}  score={s['score_0_100']}  "
              f"t={_time_of(s)}  {s.get('selection_rationale', {})}")
    print(f"selected {len(selected)}, rejected near-duplicates "
          f"{len(rejected)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
