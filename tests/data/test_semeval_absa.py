"""Synthetic XML, conflict policy, split and test-access guard checks."""

from cfip.data.semeval_absa import (
    annotation_diagnostics,
    apply_conflict_policy,
    parse_semeval_xml,
    prepare_absa_data,
    split_training_records,
)


def _xml(path, sid, domain="laptops"):
    text = "great battery life"
    path.write_text(
        f'''<sentences><sentence id="{sid}"><text>{text}</text><aspectTerms>
        <aspectTerm term="great" polarity="positive" from="0" to="5"/>
        <aspectTerm term="battery" polarity="conflict" from="6" to="13"/>
        <aspectTerm term="battery" polarity="conflict" from="6" to="13"/>
        <aspectTerm term="battery life" polarity="negative" from="6" to="18"/>
        <aspectTerm term="NULL" polarity="neutral" from="0" to="0"/>
        <aspectTerm term="" polarity="neutral" from="4" to="4"/>
        </aspectTerms></sentence>
        <sentence id="empty"><text>No aspect here.</text></sentence></sentences>''',
        encoding="utf-8",
    )
    return path


def test_xml_offsets_null_and_empty_spans_and_conflicts(tmp_path):
    records = parse_semeval_xml(_xml(tmp_path / "train.xml", "1"), domain="laptops", split="train")
    aspects = records[0]["aspect_terms"]
    assert [(term["term"], term["start"], term["end"]) for term in aspects] == [
        ("great", 0, 5),
        ("battery", 6, 13),
        ("battery", 6, 13),
        ("battery life", 6, 18),
    ]
    assert all(records[0]["text"][term["start"] : term["end"]] == term["term"] for term in aspects)
    assert records[1]["aspect_terms"] == []
    diagnostics = annotation_diagnostics(records)
    assert diagnostics == {"duplicate_terms": 1, "overlapping_span_pairs": 2}
    assert len(apply_conflict_policy(records, include_conflict=False)[0]["apc_terms"]) == 2
    assert len(apply_conflict_policy(records, include_conflict=True)[0]["apc_terms"]) == 4


def test_domain_stratified_sentence_split_is_seeded_and_grouped():
    rows = [
        {"sentence_id": f"{domain}:{index}", "domain": domain, "text": "x", "aspect_terms": []}
        for domain in ("laptops", "restaurants")
        for index in range(20)
    ]
    train, val = split_training_records(rows, validation_fraction=0.1, seed=31)
    train_again, val_again = split_training_records(rows, validation_fraction=0.1, seed=31)
    assert [row["sentence_id"] for row in val] == [row["sentence_id"] for row in val_again]
    assert {row["sentence_id"] for row in train}.isdisjoint(row["sentence_id"] for row in val)
    assert len(train) == 36 and len(val) == 4
    assert {row["domain"] for row in val} == {"laptops", "restaurants"}


def test_prepare_does_not_read_official_test_without_flag(tmp_path, monkeypatch):
    train_laptop = _xml(tmp_path / "laptop.xml", "1", "laptops")
    train_restaurant = _xml(tmp_path / "restaurant.xml", "2", "restaurants")
    called = []

    def parse(path, *, domain, split):
        called.append(split)
        return parse_semeval_xml(path, domain=domain, split=split)

    monkeypatch.setattr("cfip.data.semeval_absa.parse_semeval_xml", parse)
    config = {
        "seed": 4,
        "data": {
            "files": {
                "train": {"laptops": str(train_laptop), "restaurants": str(train_restaurant)},
                "test": {"laptops": "missing-test.xml", "restaurants": "missing-test-2.xml"},
            },
            "validation_fraction": 0.5,
            "include_conflict": False,
            "output_dir": str(tmp_path / "prepared"),
        },
    }
    prepare_absa_data(config)
    assert called == ["train", "train"]
    assert (tmp_path / "prepared" / "absa_train.parquet").is_file()
    assert not (tmp_path / "prepared" / "absa_test.parquet").exists()
