"""Train a small NER subset repeatedly to diagnose BIO alignment and learning."""

from __future__ import annotations

import argparse
import importlib
import random
from collections import Counter
from typing import Any

from cfip.models.absa_ate import _pad_batch
from cfip.models.ner_eval import (
    BIO_LABELS,
    _docbin_path,
    _docs_to_examples,
    _load_docbin,
    _torch_predict,
    evaluate_entities,
)
from cfip.utils.config import add_config_arguments, load_yaml
from cfip.utils.seed import set_seed


def main() -> None:
    """Train on 20 configured training reviews and report per-epoch diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser, default_config="configs/ner_transformer.yaml")
    args = parser.parse_args()
    config = load_yaml(args.config)
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    seed = int(config["seed"])
    set_seed(seed)
    rows = _load_docbin(_docbin_path(config, "train"))
    if len(rows) < 20:
        raise ValueError(f"Overfit check needs 20 training reviews; found {len(rows)}")
    rows = random.Random(seed).sample(rows, 20)
    model_config = config["model"]
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(model_config["name"]), use_fast=True, local_files_only=True
    )
    if not tokenizer.is_fast:
        raise ValueError("NER overfit check requires a fast tokenizer")
    max_length = int(model_config["max_length"])
    examples = _docs_to_examples(rows, tokenizer, max_length)
    masked_tag_counts = Counter(
        BIO_LABELS[label] for row in examples for label in row["labels"] if label >= 0
    )
    if not any(tag != "O" for tag in masked_tag_counts):
        raise ValueError("No non-O BIO labels were produced for the selected training reviews")
    model = transformers.AutoModelForTokenClassification.from_pretrained(
        str(model_config["name"]),
        num_labels=len(BIO_LABELS),
        id2label={index: tag for index, tag in enumerate(BIO_LABELS)},
        label2id={tag: index for index, tag in enumerate(BIO_LABELS)},
        local_files_only=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    batch_size = int(config["training"]["batch_size"])
    for epoch in range(1, 41):
        model.train()
        set_seed(seed + epoch)
        epoch_losses: list[float] = []
        order = torch.randperm(len(examples)).tolist()
        for offset in range(0, len(order), batch_size):
            batch_rows = [examples[index] for index in order[offset : offset + batch_size]]
            batch = _pad_batch(batch_rows, tokenizer, torch)
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().float().cpu()))
        predictions = _torch_predict(
            model,
            tokenizer,
            rows,
            torch=torch,
            batch_size=batch_size,
            max_length=max_length,
        )
        predicted_tag_counts = _predicted_tag_counts(
            model, tokenizer, rows, torch, batch_size, max_length
        )
        metrics = evaluate_entities(rows, predictions, bootstrap_resamples=0, seed=seed)
        mean_loss = sum(epoch_losses) / max(len(epoch_losses), 1)
        print(
            f"epoch={epoch:02d} mean_train_loss={mean_loss:.6f} "
            f"predicted_bio_tags={dict(sorted(predicted_tag_counts.items()))} "
            f"train_entity_f1={metrics['micro']['f1']:.4f}"
        )


def _predicted_tag_counts(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    torch: Any,
    batch_size: int,
    max_length: int,
) -> Counter[str]:
    """Count BIO tags at each review's first sub-token after inference."""
    examples = _docs_to_examples(rows, tokenizer, max_length)
    counts: Counter[str] = Counter()
    device = next(model.parameters()).device
    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(examples), batch_size):
            batch_rows = examples[offset : offset + batch_size]
            batch = _pad_batch(batch_rows, tokenizer, torch)
            inputs = {key: value.to(device) for key, value in batch.items() if key != "labels"}
            logits = model(**inputs).logits.argmax(dim=-1).cpu().tolist()
            for row, tag_ids in zip(batch_rows, logits, strict=True):
                counts.update(BIO_LABELS[tag_ids[index]] for index in row["first_token_indices"])
    return counts


if __name__ == "__main__":
    main()
