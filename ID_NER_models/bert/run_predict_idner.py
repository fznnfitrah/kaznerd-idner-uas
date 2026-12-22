import sys

import numpy as np
import transformers
from transformers import AutoTokenizer, AutoModelForTokenClassification

LABEL_NAMES = [
    "O",
    "B-ADVO", "I-ADVO",
    "B-ARTV", "I-ARTV",
    "B-CRIA", "I-CRIA",
    "B-DEFN", "I-DEFN",
    "B-JUDG", "I-JUDG",
    "B-JUDP", "I-JUDP",
    "B-PENA", "I-PENA",
    "B-PROS", "I-PROS",
    "B-PUNI", "I-PUNI",
    "B-REGI", "I-REGI",
    "B-TIMV", "I-TIMV",
    "B-VERN", "I-VERN",
]
LABELS_DICT = {i: label for i, label in enumerate(LABEL_NAMES)}

if len(sys.argv) < 3:
    print(
        "Usage: python run_predict_idner.py <model_checkpoint_dir> '<kalimat>' [--model bert|roberta]\n"
        "Example: python run_predict_idner.py bert-base-multilingual-cased-finetuned-ner-idner \"Terdakwa dijatuhi pidana penjara.\""
    )
    raise SystemExit(1)

model_checkpoint = sys.argv[1]
input_sent = sys.argv[2]
model_name = "bert"
if len(sys.argv) >= 5 and sys.argv[3] == "--model":
    model_name = sys.argv[4].lower()

tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
assert isinstance(tokenizer, transformers.PreTrainedTokenizerFast)
tokenized_inputs = tokenizer(input_sent, return_tensors="pt", truncation=True, max_length=160)

model = AutoModelForTokenClassification.from_pretrained(model_checkpoint)
output = model(**tokenized_inputs)
predictions = np.argmax(output.logits.detach().numpy(), axis=2)

# Group subword ids by word id, then decode each word back to text.
input_ids = tokenized_inputs["input_ids"][0].tolist()
word_ids = tokenized_inputs.word_ids(batch_index=0)
word_token_ids = []
word_labels = []
previous_word_idx = None
for idx, word_idx in enumerate(word_ids):
    if word_idx is None:
        continue
    if word_idx != previous_word_idx:
        word_token_ids.append([input_ids[idx]])
        word_labels.append(LABELS_DICT.get(int(predictions[0][idx]), f"ID_{int(predictions[0][idx])}"))
        previous_word_idx = word_idx
    else:
        word_token_ids[-1].append(input_ids[idx])

words = [tokenizer.decode(ids, skip_special_tokens=True) for ids in word_token_ids]
assert len(words) == len(word_labels), f"Mismatch: {len(words)} words vs {len(word_labels)} labels"
for word, label in zip(words, word_labels):
    print(word, label)
