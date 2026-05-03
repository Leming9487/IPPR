import argparse
import json
import re
from pathlib import Path

import cv2
from paddleocr import PaddleOCR


def clean_text(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", text).upper()


def syntax_correct(text: str) -> str:
    s = clean_text(text).replace("I", "1").replace("O", "0")
    if not s:
        return ""
    if s[0] == "8":
        s = "B" + s[1:]
    elif s[0].isdigit():
        s = {
            "0": "D", "1": "T", "2": "Z", "3": "B", "4": "A",
            "5": "S", "6": "G", "7": "T", "9": "P",
        }.get(s[0], s[0]) + s[1:]

    m = re.match(r"^([A-Z]+)(.*)$", s)
    if m and len(m.group(1)) > 3:
        overflow = m.group(1)[3:] + m.group(2)
        overflow = "".join({
            "B": "6", "S": "5", "Z": "2", "A": "4",
            "G": "6", "T": "7",
        }.get(c, c) for c in overflow)
        s = m.group(1)[:3] + overflow

    m = re.match(r"^([A-Z]{1,3})([0-9]+)([A-Z]+)$", s)
    if m:
        s = m.group(1) + m.group(2)
    return re.sub(r"^([A-Z]{1,3})0+([0-9]+)$", r"\1\2", s)


def flatten(result):
    if not result:
        return []
    if len(result) == 1 and isinstance(result[0], list):
        return result[0]
    return result


def bounds(box):
    return (
        min(p[0] for p in box), min(p[1] for p in box),
        max(p[0] for p in box), max(p[1] for p in box),
    )


def union_box(a, b):
    ax1, ay1, ax2, ay2 = bounds(a)
    bx1, by1, bx2, by2 = bounds(b)
    x1, y1, x2, y2 = min(ax1, bx1), min(ay1, by1), max(ax2, bx2), max(ay2, by2)
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def candidate_score(text, confidence, box):
    corrected = syntax_correct(text)
    score = confidence * 10
    if re.fullmatch(r"[A-Z]{1,3}[0-9]{1,4}", corrected):
        score += 50
    if 5 <= len(corrected) <= 7:
        score += 10
    if any(c.isalpha() for c in corrected) and any(c.isdigit() for c in corrected):
        score += 10
    x1, y1, x2, y2 = bounds(box)
    ratio = (x2 - x1) / max(y2 - y1, 1)
    if 1.0 <= ratio <= 10:
        score += 5
    return score


def add_stacked_candidates(cands):
    original = list(cands)
    for upper in original:
        if not re.fullmatch(r"[A-Z]{1,3}", upper["raw_text"]):
            continue
        ux1, uy1, ux2, uy2 = bounds(upper["box"])
        ucx = (ux1 + ux2) / 2
        for lower in original:
            if not re.fullmatch(r"[0-9]{1,4}", lower["raw_text"]):
                continue
            lx1, ly1, lx2, ly2 = bounds(lower["box"])
            lcx = (lx1 + lx2) / 2
            gap = ly1 - uy2
            close_x = abs(ucx - lcx) <= max(ux2 - ux1, lx2 - lx1) * 0.9
            close_y = -10 <= gap <= max(uy2 - uy1, ly2 - ly1) * 3.0
            if close_x and close_y:
                raw = upper["raw_text"] + lower["raw_text"]
                box = union_box(upper["box"], lower["box"])
                conf = min(upper["confidence"], lower["confidence"])
                cands.append({
                    "raw_text": raw,
                    "corrected_text": syntax_correct(raw),
                    "confidence": conf,
                    "score": candidate_score(raw, conf, box) + 30,
                    "box": box,
                    "source": "stacked_merge",
                })


def draw_box(image, box, label, selected=False):
    color = (0, 255, 0) if selected else (0, 180, 255)
    pts = [(int(x), int(y)) for x, y in box]
    for i in range(4):
        cv2.line(image, pts[i], pts[(i + 1) % 4], color, 2)
    cv2.putText(image, label, (pts[0][0], max(18, pts[0][1] - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--json-out", required=True)
    parser.add_argument("--annotated-out", required=True)
    args = parser.parse_args()

    image_path = Path(args.image)
    output = {
        "status": "FAIL",
        "raw_text": "",
        "corrected_text": "",
        "confidence": 0.0,
        "score": 0.0,
        "detections": [],
        "error": "",
    }

    try:
        ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False, use_gpu=False)
        result = flatten(ocr.ocr(str(image_path), cls=True))
        cands = []
        for box, rec in result:
            text, conf = rec
            raw = clean_text(text)
            if not raw:
                continue
            cands.append({
                "raw_text": raw,
                "corrected_text": syntax_correct(raw),
                "confidence": float(conf),
                "score": candidate_score(raw, float(conf), box),
                "box": box,
                "source": "paddle",
            })
        add_stacked_candidates(cands)

        best = max(cands, key=lambda c: c["score"]) if cands else None
        if best:
            output.update({
                "status": "OK",
                "raw_text": best["raw_text"],
                "corrected_text": best["corrected_text"],
                "confidence": best["confidence"],
                "score": best["score"],
            })

        image = cv2.imread(str(image_path))
        if image is not None:
            for c in cands:
                draw_box(image, c["box"],
                         f"{c['raw_text']}->{c['corrected_text']} {c['confidence']:.2f}",
                         selected=(best is not None and c is best))
            cv2.imwrite(str(args.annotated_out), image)

        output["detections"] = [
            {
                "raw_text": c["raw_text"],
                "corrected_text": c["corrected_text"],
                "confidence": c["confidence"],
                "score": c["score"],
                "source": c["source"],
            }
            for c in cands
        ]
    except Exception as exc:
        output["error"] = str(exc)

    Path(args.json_out).write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
