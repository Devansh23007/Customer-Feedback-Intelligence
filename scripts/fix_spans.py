"""Expand misaligned spans in a Label Studio export to whole spaCy tokens.

Only spans that the converter reports as dropped_unresolved are touched
(read from alignment_report.csv). The original export is never modified.
"""

import argparse
import csv
import json
from pathlib import Path

import spacy


def latest_annotation(task):
    anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    if not anns:
        return None
    return max(anns, key=lambda a: (a.get("updated_at") or "", a.get("id") or 0))


def main(export_path, report_path, out_path):
    nlp = spacy.blank("en")
    tasks = json.loads(Path(export_path).read_text(encoding="utf-8"))
    with open(report_path, newline="", encoding="utf-8-sig") as fh:
        todo = [r for r in csv.DictReader(fh) if r["action"] == "dropped_unresolved"]
    wanted = {(r["review_id"], int(r["start"]), int(r["end"]), r["label"]) for r in todo}
    fixed = 0
    for t in tasks:
        ann = latest_annotation(t)
        if ann is None:
            continue
        text = t["data"]["text"]
        doc = nlp.make_doc(text)
        for r in ann["result"]:
            v = r.get("value", {})
            if r.get("type") != "labels":
                continue
            key = (t["data"]["review_id"], v["start"], v["end"], v["labels"][0])
            if key not in wanted:
                continue
            span = doc.char_span(v["start"], v["end"], alignment_mode="expand")
            if span is None:
                print("could not repair:", key, repr(text[v["start"] : v["end"]]))
                continue
            print(
                f"{v['labels'][0]:8s} {text[v['start'] : v['end']]!r} -> {span.text!r}"
                f"  [{v['start']}:{v['end']} -> {span.start_char}:{span.end_char}]"
            )
            v["start"], v["end"], v["text"] = span.start_char, span.end_char, span.text
            fixed += 1
    Path(out_path).write_text(json.dumps(tasks, ensure_ascii=False), encoding="utf-8")
    print(f"repaired {fixed} of {len(wanted)} spans; wrote {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("export")
    p.add_argument("alignment_report")
    p.add_argument("out")
    a = p.parse_args()
    main(a.export, a.alignment_report, a.out)
