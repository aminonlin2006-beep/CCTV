#!/usr/bin/env python3
"""End-to-end pipeline for one real DVR file, layers kept separate.

  <out>/00_raw/             probe report + decoded frames + PTS manifest
  <out>/01_non_generative/  CLAHE + bilateral + mild unsharp copies of the
                            selected frames, parameters recorded. Geometry
                            and visible features are not altered.
  <out>/02_generative/      empty by design: generative models are run
                            separately, labelled AI-ESTIMATED, never mixed
                            into the evidence layers, and never paid cloud.
  <out>/reports/            face-quality ranking + complementary selection

No DVR/camera setting is touched. No paid service is used.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_frames  # noqa: E402
import face_quality  # noqa: E402
import probe_video  # noqa: E402
import select_complementary  # noqa: E402

NON_GEN_PARAMS = {
    "method": "CLAHE(LAB L, clip=2.0, tile=8x8) -> bilateral(d=5, "
              "sigmaColor=40, sigmaSpace=40) -> unsharp(amount=0.35, "
              "radius=1.2)",
    "generative": False,
    "geometry_altered": False,
}


def non_generative_enhance(src: Path, dst: Path):
    import cv2
    import numpy as np
    img = cv2.imread(str(src))
    if img is None:
        raise SystemExit(f"unreadable {src}")
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    img = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    img = cv2.bilateralFilter(img, 5, 40, 40)
    blur = cv2.GaussianBlur(img, (0, 0), 1.2)
    img = cv2.addWeighted(img, 1.35, blur, -0.35, 0)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), img)


def run(video: Path, out: Path, every=25, select_count=8,
        roi=None, start=None, end=None, yunet_model=None):
    raw_dir = out / "00_raw"
    nongen_dir = out / "01_non_generative"
    gen_dir = out / "02_generative"
    reports = out / "reports"
    for d in (raw_dir, nongen_dir, gen_dir, reports):
        d.mkdir(parents=True, exist_ok=True)

    profile_path = Path(__file__).resolve().parent.parent / \
        "config" / "source_profile.json"
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    probe = probe_video.analyse(video, profile)
    (reports / "probe.json").write_text(
        json.dumps([probe], ensure_ascii=False, indent=2), encoding="utf-8")
    (reports / "probe.md").write_text(
        "# گزارش FFprobe\n\n" + probe_video.to_markdown(probe),
        encoding="utf-8")

    meta = extract_frames.extract(video, raw_dir, every=every,
                                  start_s=start, end_s=end)
    frame_paths = [raw_dir / f["file"] for f in meta["frames"]]
    quality = []
    by_name = {f["file"]: f for f in meta["frames"]}
    for p in frame_paths:
        r = face_quality.assess_image(p, roi=roi, yunet_model=yunet_model)
        r["relative_time_s"] = by_name[p.name]["relative_time_s"]
        r["pts_time_epoch_s"] = by_name[p.name]["pts_time_epoch_s"]
        quality.append(r)
    quality.sort(key=face_quality.rank_key, reverse=True)
    for i, r in enumerate(quality, 1):
        r["rank"] = i
    (reports / "face_quality.json").write_text(
        json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")

    selected, rejected = select_complementary.select(quality,
                                                     count=select_count)
    (reports / "selected_complementary.json").write_text(
        json.dumps({"selected_count": len(selected), "selected": selected,
                    "rejected_near_duplicates": rejected},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    enhanced = []
    for s in selected:
        src = Path(s["path"])
        dst = nongen_dir / (src.stem + "_nongen.png")
        non_generative_enhance(src, dst)
        enhanced.append({"source_raw": src.name, "output": dst.name,
                         "relative_time_s": s.get("relative_time_s"),
                         **NON_GEN_PARAMS})
    (nongen_dir / "manifest.json").write_text(
        json.dumps({"layer": "01_non_generative", "files": enhanced},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    (gen_dir / "README_FA.md").write_text(
        "# لایهٔ مولد — خالی به‌صورت عمدی\n\n"
        "هیچ مدل مولدی در این اجرا اجرا نشده است. خروجی مولد "
        "(CodeFormer/GFPGAN/DicFace/…) فقط در همین پوشه، با برچسب "
        "AI-ESTIMATED و پس از گیت سخت (سبیل، جهت دست، هندسه) قرار "
        "می‌گیرد و هرگز سند نیست.\n", encoding="utf-8")
    layers = {
        "source_file": video.name,
        "layers": {
            "00_raw": "decoded frames + PTS manifest, no processing",
            "01_non_generative": NON_GEN_PARAMS,
            "02_generative": "empty in this run; AI-ESTIMATED only, "
                             "never evidence",
        },
        "probe_all_match_dvr_profile": probe.get("all_match"),
        "frames_extracted": meta["extracted_count"],
        "frames_selected": len(selected),
    }
    (out / "LAYERS.json").write_text(
        json.dumps(layers, ensure_ascii=False, indent=2), encoding="utf-8")
    return layers


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--select", type=int, default=8)
    ap.add_argument("--roi", help="manual face ROI x,y,w,h")
    ap.add_argument("--yunet-model", type=Path,
                    help="YuNet ONNX for face ROI detection")
    ap.add_argument("--start", type=float)
    ap.add_argument("--end", type=float)
    args = ap.parse_args(argv)
    roi = tuple(int(v) for v in args.roi.split(",")) if args.roi else None
    layers = run(args.video, args.out, every=args.every,
                 select_count=args.select, roi=roi, yunet_model=args.yunet_model,
                 start=args.start, end=args.end)
    print(json.dumps(layers, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
