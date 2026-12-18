"""Review BRAND spans in a Label Studio export.

make  : write a CSV with one row per BRAND span (fill keep with 1 or 0).
apply : write a copy of the export without the BRAND spans marked 0.
The original export is never modified.
"""

import argparse
import csv
import json
from pathlib import Path


def latest_annotation(task):
    anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    if not anns:
        return None
    return max(anns, key=lambda a: (a.get("updated_at") or "", a.get("id") or 0))


def brand_results(task):
    ann = latest_annotation(task)
    if ann is None:
        return []
    return [
        r
        for r in ann.get("result", [])
        if r.get("type") == "labels" and r["value"]["labels"][0] == "BRAND"
    ]


def make(export_path, sheet_path):
    tasks = json.loads(Path(export_path).read_text(encoding="utf-8"))
    rows = []
    for t in tasks:
        text = t["data"]["text"]
        for r in brand_results(t):
            v = r["value"]
            ctx = text[max(0, v["start"] - 60) : v["end"] + 60].replace("\n", " ")
            rows.append(
                {
                    "review_id": t["data"]["review_id"],
                    "start": v["start"],
                    "end": v["end"],
                    "span": text[v["start"] : v["end"]],
                    "context": ctx,
                    "keep": "",
                }
            )
    with open(sheet_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} BRAND spans from {len(tasks)} reviews to {sheet_path}")


def apply(export_path, sheet_path, out_path):
    tasks = json.loads(Path(export_path).read_text(encoding="utf-8"))
    with open(sheet_path, newline="", encoding="utf-8-sig") as fh:
        sheet = list(csv.DictReader(fh))
    blanks = [i + 2 for i, r in enumerate(sheet) if r["keep"].strip() not in {"0", "1"}]
    if blanks:
        raise SystemExit(f"keep must be 1 or 0 on every row; fix sheet rows: {blanks[:20]}")
    drop = {
        (r["review_id"], int(r["start"]), int(r["end"])) for r in sheet if r["keep"].strip() == "0"
    }
    removed = 0
    for t in tasks:
        ann = latest_annotation(t)
        if ann is None:
            continue
        keep = []
        for r in ann["result"]:
            v = r.get("value", {})
            key = (t["data"]["review_id"], v.get("start"), v.get("end"))
            is_brand = r.get("type") == "labels" and v.get("labels", [""])[0] == "BRAND"
            if is_brand and key in drop:
                removed += 1
            else:
                keep.append(r)
        ann["result"] = keep
    Path(out_path).write_text(json.dumps(tasks, ensure_ascii=False), encoding="utf-8")
    print(f"removed {removed} of {len(drop)} rejected spans; wrote {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("make")
    a.add_argument("export")
    a.add_argument("sheet")
    b = sub.add_parser("apply")
    b.add_argument("export")
    b.add_argument("sheet")
    b.add_argument("out")
    args = p.parse_args()
    if args.cmd == "make":
        make(args.export, args.sheet)
    else:
        apply(args.export, args.sheet, args.out)
