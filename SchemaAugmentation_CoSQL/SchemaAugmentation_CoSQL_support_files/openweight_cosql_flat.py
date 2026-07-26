"""Run reproducible open-weight Text-to-SQL experiments on the CoSQL dataset.

This file provides the helpers imported by the accompanying Colab notebooks and
the command-line experiment runner used by the OpenWeight, PromptTuning, and
SchemaAugmentation notebooks.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
DEFAULT_METHODS = ("no_history", "last_2_turns", "full_history")
DEFAULT_PROMPT_VARIANTS = ("baseline",)
DEFAULT_SCHEMA_FORMATS = ("typed_fk",)


@dataclass(frozen=True)
class TurnExample:
    sample_id: int
    dialogue_id: int
    db_id: str
    turn_id: int
    question: str
    gold_sql: str
    history: str


def load_cosql_turns(dataset_dir: Path | str, split: str = "dev") -> list[TurnExample]:
    """Flatten CoSQL dialogues into one example per conversational turn."""
    dataset_dir = Path(dataset_dir)
    path = dataset_dir / "sql_state_tracking" / f"cosql_{split}.json"
    if not path.exists():
        raise FileNotFoundError(f"CoSQL split was not found: {path}")

    dialogues = json.loads(path.read_text(encoding="utf-8"))
    examples: list[TurnExample] = []
    sample_id = 0

    for dialogue_id, dialogue in enumerate(dialogues):
        db_id = dialogue["database_id"]
        previous_lines: list[str] = []

        for turn_id, turn in enumerate(dialogue["interaction"]):
            question = turn["utterance"].strip()
            gold_sql = turn["query"].strip()
            examples.append(
                TurnExample(
                    sample_id=sample_id,
                    dialogue_id=dialogue_id,
                    db_id=db_id,
                    turn_id=turn_id,
                    question=question,
                    gold_sql=gold_sql,
                    history="\n".join(previous_lines),
                )
            )
            previous_lines.append(f"User: {question}")
            previous_lines.append(f"SQL: {gold_sql}")
            sample_id += 1

    return examples


def load_schemas(dataset_dir: Path | str) -> dict[str, dict[str, Any]]:
    """Load CoSQL database schemas and index them by database id."""
    path = Path(dataset_dir) / "tables.json"
    if not path.exists():
        raise FileNotFoundError(f"CoSQL schema file was not found: {path}")
    schemas = json.loads(path.read_text(encoding="utf-8"))
    return {schema["db_id"]: schema for schema in schemas}


def _schema_parts(schema: dict[str, Any]) -> tuple[list[str], list[list[dict[str, Any]]], list[tuple[str, str]]]:
    table_names = schema["table_names_original"]
    column_names = schema["column_names_original"]
    column_types = schema["column_types"]
    primary_keys = set(schema.get("primary_keys", []))
    foreign_keys = schema.get("foreign_keys", [])

    columns_by_table: list[list[dict[str, Any]]] = [[] for _ in table_names]
    column_lookup: dict[int, tuple[str, str]] = {}

    for column_id, ((table_id, column_name), column_type) in enumerate(zip(column_names, column_types)):
        if table_id == -1:
            continue
        item = {
            "id": column_id,
            "name": column_name,
            "type": column_type,
            "primary_key": column_id in primary_keys,
        }
        columns_by_table[table_id].append(item)
        column_lookup[column_id] = (table_names[table_id], column_name)

    foreign_key_pairs = [
        (f"{column_lookup[source][0]}.{column_lookup[source][1]}",
         f"{column_lookup[target][0]}.{column_lookup[target][1]}")
        for source, target in foreign_keys
        if source in column_lookup and target in column_lookup
    ]
    return table_names, columns_by_table, foreign_key_pairs


def serialize_schema(schema: dict[str, Any], schema_format: str = "typed_fk") -> str:
    """Serialize a CoSQL schema using one of the formats used in the notebooks."""
    table_names, columns_by_table, foreign_keys = _schema_parts(schema)
    valid_formats = {"simple", "typed", "typed_fk", "ddl", "fk_verbose"}
    if schema_format not in valid_formats:
        raise ValueError(f"Unknown schema format {schema_format!r}. Choose from {sorted(valid_formats)}")

    foreign_key_map = {source: target for source, target in foreign_keys}
    blocks: list[str] = []

    for table_name, columns in zip(table_names, columns_by_table):
        if schema_format == "simple":
            names = ", ".join(column["name"] for column in columns)
            blocks.append(f"Table: {table_name}\nColumns: {names}")
            continue

        if schema_format == "ddl":
            definitions = []
            for column in columns:
                suffix = " PRIMARY KEY" if column["primary_key"] else ""
                definitions.append(f"  {column['name']} {column['type']}{suffix}")
            blocks.append(f"CREATE TABLE {table_name} (\n" + ",\n".join(definitions) + "\n);")
            continue

        if schema_format == "typed":
            lines = []
            for column in columns:
                notes = [column["type"]]
                if column["primary_key"]:
                    notes.append("primary key")
                lines.append(f"- {column['name']} ({', '.join(notes)})")
            blocks.append(f"Table: {table_name}\nColumns:\n" + "\n".join(lines))
            continue

        if schema_format == "fk_verbose":
            lines = []
            for column in columns:
                source = f"{table_name}.{column['name']}"
                notes = [column["type"]]
                if column["primary_key"]:
                    notes.append("primary key")
                if source in foreign_key_map:
                    notes.append(f"foreign key -> {foreign_key_map[source]}")
                lines.append(f"- {column['name']} ({', '.join(notes)})")
            blocks.append(f"Table: {table_name}\nColumns:\n" + "\n".join(lines))
            continue

        items = []
        for column in columns:
            notes = [f"type={column['type']}"]
            if column["primary_key"]:
                notes.append("primary_key")
            items.append(f"{column['name']} {' '.join(notes)}")
        blocks.append(f"Table: {table_name}\nColumns: " + ", ".join(items))

    result = "\n\n".join(blocks)
    if foreign_keys and schema_format in {"typed_fk", "ddl", "fk_verbose"}:
        heading = "-- Foreign keys" if schema_format == "ddl" else "Foreign keys:"
        prefix = "-- " if schema_format == "ddl" else "- "
        result += "\n\n" + heading + "\n"
        result += "\n".join(f"{prefix}{source} -> {target}" for source, target in foreign_keys)
    return result


def _last_history_turns(history: str, count: int = 2) -> str:
    lines = history.splitlines() if history else []
    return "\n".join(lines[-2 * count:])


def build_prompt(
    example: TurnExample,
    schema_text: str,
    history_method: str,
    prompt_variant: str,
) -> tuple[str, list[tuple[str, int, int]]]:
    """Build a prompt and return character ranges for attention diagnostics."""
    if history_method == "no_history":
        history = ""
    elif history_method == "last_2_turns":
        history = _last_history_turns(example.history, count=2)
    elif history_method == "full_history":
        history = example.history
    else:
        raise ValueError(f"Unknown history method: {history_method}")

    instructions = {
        "baseline": (
            "Convert the question to SQLite SQL. Use only the provided schema. "
            "Return one SQL query and no explanation."
        ),
        "schema_focus": (
            "Generate one valid SQLite query. First ground every table and column "
            "in the schema, then return SQL only."
        ),
        "join_focus": (
            "Generate one valid SQLite query. Pay special attention to primary keys, "
            "foreign keys, and necessary joins. Return SQL only."
        ),
        "history_aware": (
            "Generate one valid SQLite query. Resolve references using the dialogue "
            "history while preserving the database schema. Return SQL only."
        ),
    }
    if prompt_variant not in instructions:
        raise ValueError(f"Unknown prompt variant: {prompt_variant}")

    sections: list[tuple[str, str]] = [
        ("instruction", instructions[prompt_variant]),
        ("schema", f"Database schema:\n{schema_text}"),
    ]
    if history:
        label = "Recent dialogue history" if history_method == "last_2_turns" else "Full dialogue history"
        sections.append(("history", f"{label}:\n{history}"))
    sections.append(("question", f"Question:\n{example.question}"))
    sections.append(("other_prompt", "SQL:"))

    chunks: list[str] = []
    ranges: list[tuple[str, int, int]] = []
    cursor = 0
    for name, text in sections:
        if chunks:
            chunks.append("\n\n")
            cursor += 2
        start = cursor
        chunks.append(text)
        cursor += len(text)
        ranges.append((name, start, cursor))
    return "".join(chunks), ranges


def normalize_sql(sql: Any) -> str:
    if sql is None:
        return ""
    text = str(sql).strip().strip("`")
    text = re.sub(r"^sql\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip().rstrip(";")
    return text.lower()


def extract_sql(text: str) -> str:
    text = text.strip()
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    match = re.search(r"\b(select|with|pragma)\b", text, flags=re.IGNORECASE)
    if match:
        text = text[match.start():]
    if ";" in text:
        text = text.split(";", 1)[0] + ";"
    return text.strip()


def _normalise_result(rows: Iterable[tuple[Any, ...]]) -> list[tuple[str, ...]]:
    normalised = [tuple("" if value is None else str(value) for value in row) for row in rows]
    try:
        return sorted(normalised)
    except TypeError:
        return normalised


def execute_sql(database_path: Path, sql: str) -> tuple[bool, list[tuple[Any, ...]] | None, str | None]:
    try:
        with sqlite3.connect(database_path) as connection:
            cursor = connection.execute(sql)
            return True, cursor.fetchall(), None
    except Exception as error:
        return False, None, str(error)


def _token_set(sql: str, kind: str) -> set[str]:
    normalised = normalize_sql(sql)
    keywords = {
        "select", "from", "where", "join", "left", "right", "inner", "outer",
        "group", "by", "order", "having", "limit", "union", "intersect", "except",
        "distinct", "and", "or", "not", "in", "like", "between", "as", "on",
    }
    if kind == "keyword":
        return {token for token in re.findall(r"[a-z_]+", normalised) if token in keywords}
    if kind == "table":
        return {
            match.lower()
            for match in re.findall(r"(?:from|join)\s+([a-z_][\w]*)", normalised, flags=re.IGNORECASE)
        }
    identifiers = set(re.findall(r"\b[a-z_][\w]*\b", normalised))
    return identifiers - keywords


def _precision_recall_f1(gold: set[str], predicted: set[str]) -> tuple[float, float, float]:
    if not gold and not predicted:
        return 1.0, 1.0, 1.0
    overlap = len(gold & predicted)
    precision = overlap / len(predicted) if predicted else 0.0
    recall = overlap / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def _select_examples(
    examples: list[TurnExample],
    limit: int,
    sample_mode: str,
    seed: int,
    skip_ids: set[int],
) -> list[TurnExample]:
    if limit <= 0 or limit >= len(examples):
        selected = list(examples)
    elif sample_mode == "first":
        selected = examples[:limit]
    elif sample_mode == "random":
        indexes = random.Random(seed).sample(range(len(examples)), limit)
        selected = [examples[index] for index in indexes]
    else:
        raise ValueError("sample_mode must be 'first' or 'random'")
    return [example for example in selected if example.sample_id not in skip_ids]


class OpenWeightGenerator:
    def __init__(self, model_name: str, max_input_tokens: int, max_new_tokens: int):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        self.device = next(self.model.parameters()).device
        self.model.eval()

    def generate(self, prompt: str, want_attention: bool = False) -> tuple[str, dict[str, Any]]:
        encoded = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
            return_offsets_mapping=self.tokenizer.is_fast,
        )
        offsets = encoded.pop("offset_mapping", None)
        encoded = {name: value.to(self.device) for name, value in encoded.items()}
        prompt_length = encoded["input_ids"].shape[1]

        with self.torch.no_grad():
            generated = self.model.generate(
                **encoded,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_attentions=want_attention,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        new_tokens = generated.sequences[0, prompt_length:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        diagnostic = {
            "attention_available": False,
            "token_ids": encoded["input_ids"][0].detach().cpu().tolist(),
            "offsets": offsets[0].tolist() if offsets is not None else None,
            "weights": None,
        }

        if want_attention and getattr(generated, "attentions", None):
            try:
                last_step = generated.attentions[-1]
                last_layer = last_step[-1][0]
                weights = last_layer.mean(dim=0)[-1, :prompt_length]
                weights = weights / weights.sum().clamp_min(1e-12)
                diagnostic["attention_available"] = True
                diagnostic["weights"] = weights.detach().float().cpu().tolist()
            except (IndexError, TypeError, AttributeError):
                pass
        return extract_sql(text), diagnostic


def _attention_row(
    diagnostic: dict[str, Any],
    ranges: list[tuple[str, int, int]],
    tokenizer: Any,
) -> dict[str, Any]:
    values = {
        "attention_available": bool(diagnostic["attention_available"]),
        "attention_instruction": math.nan,
        "attention_other_prompt": math.nan,
        "attention_question": math.nan,
        "attention_schema": math.nan,
        "attention_history": math.nan,
        "top_attention_tokens": "",
    }
    weights = diagnostic.get("weights")
    offsets = diagnostic.get("offsets")
    if not weights or not offsets:
        return values

    totals = {name: 0.0 for name, _, _ in ranges}
    for weight, (token_start, token_end) in zip(weights, offsets):
        for name, range_start, range_end in ranges:
            if token_end > range_start and token_start < range_end:
                totals[name] += float(weight)
                break
    for name, total in totals.items():
        values[f"attention_{name}"] = total

    token_ids = diagnostic["token_ids"]
    ranked = sorted(range(min(len(weights), len(token_ids))), key=lambda index: weights[index], reverse=True)[:12]
    tokens = tokenizer.convert_ids_to_tokens([token_ids[index] for index in ranked])
    values["top_attention_tokens"] = " | ".join(tokens)
    return values


def _evaluate_prediction(
    dataset_dir: Path,
    example: TurnExample,
    predicted_sql: str,
) -> dict[str, Any]:
    database_path = dataset_dir / "database" / example.db_id / f"{example.db_id}.sqlite"
    gold_ok, gold_rows, gold_error = execute_sql(database_path, example.gold_sql)
    pred_ok, pred_rows, pred_error = execute_sql(database_path, predicted_sql)
    execution_match = (
        gold_ok and pred_ok and
        _normalise_result(gold_rows or []) == _normalise_result(pred_rows or [])
    )

    metrics: dict[str, Any] = {
        "gold_exec_ok": gold_ok,
        "pred_exec_ok": pred_ok,
        "execution_match": execution_match,
        "exec_error": pred_error if not pred_ok else gold_error if not gold_ok else "",
        "exact_match": normalize_sql(example.gold_sql) == normalize_sql(predicted_sql),
    }
    for kind in ("table", "column", "keyword"):
        precision, recall, f1 = _precision_recall_f1(
            _token_set(example.gold_sql, kind),
            _token_set(predicted_sql, kind),
        )
        metrics[f"{kind}_precision"] = precision
        metrics[f"{kind}_recall"] = recall
        metrics[f"{kind}_f1"] = f1
    return metrics


def _summarise(predictions: Any) -> Any:
    import pandas as pd

    group_columns = ["schema_format", "prompt_variant", "history_method"]
    metric_columns = [
        "exact_match", "pred_exec_ok", "execution_match",
        "table_precision", "table_recall", "table_f1",
        "column_precision", "column_recall", "column_f1",
        "keyword_precision", "keyword_recall", "keyword_f1",
    ]
    summary = predictions.groupby(group_columns, dropna=False)[metric_columns].mean().reset_index()
    counts = predictions.groupby(group_columns, dropna=False).size().reset_index(name="n")
    valid = (
        predictions[predictions["pred_exec_ok"]]
        .groupby(group_columns, dropna=False)["execution_match"]
        .mean()
        .reset_index(name="accuracy_among_valid_sql")
    )
    summary = counts.merge(summary, on=group_columns, how="left")
    summary = summary.merge(valid, on=group_columns, how="left")
    summary["accuracy_among_valid_sql"] = summary["accuracy_among_valid_sql"].fillna(0.0)
    return summary


def run(args: argparse.Namespace) -> None:
    import pandas as pd
    from tqdm.auto import tqdm

    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    examples = load_cosql_turns(dataset_dir, split=args.split)
    schemas = load_schemas(dataset_dir)
    selected = _select_examples(
        examples,
        args.limit,
        args.sample_mode,
        args.seed,
        set(args.skip_sample_ids),
    )
    print(f"Loaded {len(examples)} {args.split} turns and {len(schemas)} schemas")
    print(f"Selected {len(selected)} examples")

    if args.dry_run:
        preview = {
            "example": asdict(selected[0]) if selected else None,
            "schema": serialize_schema(schemas[selected[0].db_id])[:1000] if selected else "",
        }
        (output_dir / "dry_run.json").write_text(json.dumps(preview, indent=2), encoding="utf-8")
        print(f"Dry-run preview: {output_dir / 'dry_run.json'}")
        return

    generator = OpenWeightGenerator(args.model_name, args.max_input_tokens, args.max_new_tokens)
    rows: list[dict[str, Any]] = []
    attention_rows: list[dict[str, Any]] = []
    total = len(selected) * len(args.methods) * len(args.prompt_variants) * len(args.schema_formats)

    progress = tqdm(total=total, desc="CoSQL generations")
    attention_count = 0
    for schema_format in args.schema_formats:
        for prompt_variant in args.prompt_variants:
            for history_method in args.methods:
                for example in selected:
                    schema_text = serialize_schema(schemas[example.db_id], schema_format=schema_format)
                    prompt, ranges = build_prompt(example, schema_text, history_method, prompt_variant)
                    want_attention = attention_count < args.attention_limit
                    predicted_sql, diagnostic = generator.generate(prompt, want_attention=want_attention)
                    evaluation = _evaluate_prediction(dataset_dir, example, predicted_sql)

                    row = asdict(example)
                    row.update({
                        "schema_format": schema_format,
                        "prompt_variant": prompt_variant,
                        "history_method": history_method,
                        "predicted_sql": predicted_sql,
                    })
                    row.update(evaluation)
                    rows.append(row)

                    if want_attention:
                        attention = _attention_row(diagnostic, ranges, generator.tokenizer)
                        attention.update({
                            "sample_id": example.sample_id,
                            "dialogue_id": example.dialogue_id,
                            "db_id": example.db_id,
                            "turn_id": example.turn_id,
                            "question": example.question,
                            "predicted_sql": predicted_sql,
                            "schema_format": schema_format,
                            "prompt_variant": prompt_variant,
                            "history_method": history_method,
                        })
                        attention_rows.append(attention)
                        attention_count += 1
                    progress.update(1)
    progress.close()

    predictions = pd.DataFrame(rows)
    summary = _summarise(predictions)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    if attention_rows:
        pd.DataFrame(attention_rows).to_csv(output_dir / "attention_summary.csv", index=False)

    print(f"Predictions: {output_dir / 'predictions.csv'}")
    print(f"Summary: {output_dir / 'summary.csv'}")
    if attention_rows:
        print(f"Attention summary: {output_dir / 'attention_summary.csv'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default="cosql_dataset")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sample-mode", choices=("first", "random"), default="first")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-sample-ids", type=int, nargs="*", default=[])
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    parser.add_argument("--prompt-variants", nargs="+", default=list(DEFAULT_PROMPT_VARIANTS))
    parser.add_argument("--schema-formats", nargs="+", default=list(DEFAULT_SCHEMA_FORMATS))
    parser.add_argument("--attention-limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--max-input-tokens", type=int, default=1536)
    parser.add_argument("--output-dir", default="outputs/openweight_cosql")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
