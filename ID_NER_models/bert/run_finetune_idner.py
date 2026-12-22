import os
import sys

import numpy as np
import seqeval.metrics
from seqeval.scheme import IOB2
import transformers
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)
from datasets import load_dataset
import evaluate

# Laptop-friendly defaults. Override via env vars.
# Examples:
#   MAX_TRAIN_SAMPLES=2000 MAX_EVAL_SAMPLES=500 EPOCHS=1 python run_finetune_idner.py bert
#   python run_finetune_idner.py roberta
MAX_TRAIN_SAMPLES = os.getenv("MAX_TRAIN_SAMPLES")
MAX_EVAL_SAMPLES = os.getenv("MAX_EVAL_SAMPLES")
MAX_TEST_SAMPLES = os.getenv("MAX_TEST_SAMPLES")
MAX_SEQ_LEN = int(os.getenv("MAX_SEQ_LEN", "160"))
EPOCHS = float(os.getenv("EPOCHS", "1"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "0"))  # 0 = model default
GRAD_ACCUM = int(os.getenv("GRAD_ACCUM", "0"))  # 0 = model default
LEARNING_RATE = os.getenv("LEARNING_RATE")
WEIGHT_DECAY = os.getenv("WEIGHT_DECAY")
WARMUP_STEPS = int(os.getenv("WARMUP_STEPS", "100"))
SEED = int(os.getenv("SEED", "1"))
FP16 = os.getenv("FP16", "0") == "1"  # keep False on CPU

MODEL_ARG = sys.argv[1].lower() if len(sys.argv) > 1 else "bert"
if MODEL_ARG in ("bert", "mbert"):
    model_checkpoint = os.getenv("MODEL_CHECKPOINT", "bert-base-multilingual-cased")
    batch_size = BATCH_SIZE or 8
    grad_accum = GRAD_ACCUM or 2
    learning_rate = float(LEARNING_RATE or 5e-5)
    weight_decay = float(WEIGHT_DECAY or 0.0001)
elif MODEL_ARG in ("roberta", "xlmr", "xlm-roberta"):
    # Use base by default for laptop RAM (large is ~2.2GB+ weights alone).
    model_checkpoint = os.getenv("MODEL_CHECKPOINT", "xlm-roberta-base")
    batch_size = BATCH_SIZE or 4
    grad_accum = GRAD_ACCUM or 4
    learning_rate = float(LEARNING_RATE or 2e-5)
    weight_decay = float(WEIGHT_DECAY or 0.01)
else:
    print("Usage: python run_finetune_idner.py [bert|roberta]")
    raise SystemExit(1)

print(f"Model: {model_checkpoint}")
print(f"batch_size={batch_size} grad_accum={grad_accum} epochs={EPOCHS} max_seq_len={MAX_SEQ_LEN}")


def _parse_limit(v):
    if v is None or v == "" or v.lower() == "none":
        return None
    return int(v)


MAX_TRAIN_SAMPLES = _parse_limit(MAX_TRAIN_SAMPLES)
MAX_EVAL_SAMPLES = _parse_limit(MAX_EVAL_SAMPLES)
MAX_TEST_SAMPLES = _parse_limit(MAX_TEST_SAMPLES)


def tokenize_and_align_labels(examples, tokenizer, task, label_all_tokens=False):
    tokenized_inputs = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
        max_length=MAX_SEQ_LEN,
    )
    labels = []
    for i, label in enumerate(examples[f"{task}_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(label[word_idx])
            else:
                label_ids.append(label[word_idx] if label_all_tokens else -100)
            previous_word_idx = word_idx
        labels.append(label_ids)
    tokenized_inputs["labels"] = labels
    return tokenized_inputs


def compute_metrics(p, label_list, metric):
    predictions, labels = p
    predictions = np.argmax(predictions, axis=2)
    true_predictions = [
        [label_list[p] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]
    true_labels = [
        [label_list[l] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]
    results = metric.compute(predictions=true_predictions, references=true_labels, scheme="IOB2", mode="strict")
    return {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }


def evaluate_and_report(trainer, dataset, label_list, metric, split_name):
    predictions, labels, _ = trainer.predict(dataset)
    predictions = np.argmax(predictions, axis=2)
    true_predictions = [
        [label_list[p] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]
    true_labels = [
        [label_list[l] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]
    results = metric.compute(predictions=true_predictions, references=true_labels, scheme="IOB2", mode="strict")
    print("#" * 100)
    print(f"\n{split_name}: Overall F1 {results['overall_f1']}")
    print(f"{split_name}: Total number of sentences: {len(true_labels)}")
    print(f"{split_name}: Total number of tokens: {sum(len(s) for s in true_labels)}")
    print(f"{split_name}: seqeval based results")
    print(seqeval.metrics.classification_report(true_labels, true_predictions, digits=4, mode="strict", scheme=IOB2))


task = "ner"
# Local script path (absolute) + trust_remote_code=True is required by datasets>=2.16.
SCRIPT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaznerd.py")
# force_redownload avoids stale cached builder when switching datasets.
datasets = load_dataset(SCRIPT_PATH, download_mode="force_redownload", trust_remote_code=True)
label_list = datasets["train"].features[f"{task}_tags"].feature.names
print(f"Labels ({len(label_list)}): {label_list}")

train_ds = datasets["train"]
valid_ds = datasets["validation"]
test_ds = datasets["test"]
if MAX_TRAIN_SAMPLES is not None:
    train_ds = train_ds.select(range(min(MAX_TRAIN_SAMPLES, len(train_ds))))
if MAX_EVAL_SAMPLES is not None:
    valid_ds = valid_ds.select(range(min(MAX_EVAL_SAMPLES, len(valid_ds))))
if MAX_TEST_SAMPLES is not None:
    test_ds = test_ds.select(range(min(MAX_TEST_SAMPLES, len(test_ds))))
print(f"Using samples: train={len(train_ds)} valid={len(valid_ds)} test={len(test_ds)}")

tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
assert isinstance(tokenizer, transformers.PreTrainedTokenizerFast)
data_collator = DataCollatorForTokenClassification(tokenizer)
metric = evaluate.load("seqeval")

model = AutoModelForTokenClassification.from_pretrained(model_checkpoint, num_labels=len(label_list))
model_name = model_checkpoint.split("/")[-1]
output_dir = f"{model_name}-finetuned-{task}-idner"

args_kwargs = dict(
    output_dir=output_dir,
    overwrite_output_dir=True,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    per_device_train_batch_size=batch_size,
    per_device_eval_batch_size=batch_size,
    gradient_accumulation_steps=grad_accum,
    learning_rate=learning_rate,
    num_train_epochs=EPOCHS,
    warmup_steps=WARMUP_STEPS,
    weight_decay=weight_decay,
    save_total_limit=1,
    logging_steps=50,
    seed=SEED,
    fp16=FP16,
    push_to_hub=False,
    report_to="none",
)

# Compatibility across transformers versions
try:
    args = TrainingArguments(**args_kwargs)
except TypeError:
    args_kwargs.pop("eval_strategy", None)
    args_kwargs["evaluation_strategy"] = "epoch"
    args = TrainingArguments(**args_kwargs)

tokenized_train = train_ds.map(
    tokenize_and_align_labels, batched=True,
    fn_kwargs={"tokenizer": tokenizer, "task": task}, remove_columns=train_ds.column_names,
)
tokenized_valid = valid_ds.map(
    tokenize_and_align_labels, batched=True,
    fn_kwargs={"tokenizer": tokenizer, "task": task}, remove_columns=valid_ds.column_names,
)
tokenized_test = test_ds.map(
    tokenize_and_align_labels, batched=True,
    fn_kwargs={"tokenizer": tokenizer, "task": task}, remove_columns=test_ds.column_names,
)

trainer = Trainer(
    model=model,
    args=args,
    data_collator=data_collator,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_valid,
    tokenizer=tokenizer,
    compute_metrics=lambda p: compute_metrics(p, label_list, metric),
)

trainer.train()
trainer.save_model(output_dir)
tokenizer.save_pretrained(output_dir)
print(f"Saved model/tokenizer to {output_dir}")

evaluate_and_report(trainer, tokenized_valid, label_list, metric, "Validation")
evaluate_and_report(trainer, tokenized_test, label_list, metric, "Test")
print("#" * 100)
