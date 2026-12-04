# =====================================================================
# Re-score BERT (knowledge) from its BEST saved checkpoint - no retraining
# Paste into ONE new cell at the bottom of notebook 04, Restart kernel, run ONLY this cell.
# Assumes the notebook lives in notebooks/ (paths start with ../)
# =====================================================================
import os, re, json
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForTokenClassification,
                          DataCollatorForTokenClassification, TrainingArguments, Trainer)
from seqeval.metrics import precision_score, recall_score, f1_score
from seqeval.scheme import IOB2

BASE         = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))   # = ResumeSkillSPan
MODEL_DIR    = os.path.join(BASE, "models", "bert_knowledge")
DATA_PATH    = os.path.join(BASE, "data", "df_cleaned.parquet")
RESULTS_PATH = os.path.join(BASE, "results", "bert_baseline_results.csv")

device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available() else "cpu")
print("Device:", device)

# ---------- 1. Find the best checkpoint from trainer_state.json ----------
ckpts = [d for d in os.listdir(MODEL_DIR) if re.fullmatch(r"checkpoint-\d+", d)]
last_ckpt = max(ckpts, key=lambda d: int(d.split("-")[1]))
with open(os.path.join(MODEL_DIR, last_ckpt, "trainer_state.json")) as f:
    state = json.load(f)

best_name = os.path.basename(state["best_model_checkpoint"])   # e.g. "checkpoint-903"
best_path = os.path.join(MODEL_DIR, best_name)
print(f"Checkpoints found: {sorted(ckpts, key=lambda d: int(d.split('-')[1]))}")
print(f"Best checkpoint:   {best_path}  (best val F1 during training = {state['best_metric']:.4f})")

# ---------- 2. Data + labels (same as training) ----------
df = pd.read_parquet(DATA_PATH)
unique_knowledge = sorted(set(tag for row in df["tags_knowledge"] for tag in row))
knowledge2id = {tag: i for i, tag in enumerate(unique_knowledge)}
id2knowledge = {i: tag for tag, i in knowledge2id.items()}

tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")

def align_labels_tokens(labels, word_ids):
    new_labels, current_word = [], None
    for word_id in word_ids:
        if word_id is None:
            new_labels.append(-100)
        elif word_id != current_word:
            current_word = word_id
            new_labels.append(labels[word_id])
        else:
            new_labels.append(-100)
    return new_labels

def tokenize_align(sample, label_col, label2id):
    enc = tokenizer(sample["tokens"], truncation=True, max_length=512,
                    is_split_into_words=True, return_overflowing_tokens=True, stride=50)
    labels = []
    for i, seq_idx in enumerate(enc.pop("overflow_to_sample_mapping")):
        word_ids = enc.word_ids(batch_index=i)
        label_ids = [label2id[l] for l in sample[label_col][seq_idx]]
        labels.append(align_labels_tokens(label_ids, word_ids))
    enc["labels"] = labels
    return enc

X_val  = Dataset.from_pandas(df[df["split"] == "validation"])
X_test = Dataset.from_pandas(df[df["split"] == "test"])
cols = X_val.column_names
val_tok  = X_val.map(lambda x: tokenize_align(x, "tags_knowledge", knowledge2id), batched=True, remove_columns=cols)
test_tok = X_test.map(lambda x: tokenize_align(x, "tags_knowledge", knowledge2id), batched=True, remove_columns=cols)

def get_compute_metrics(id2label):
    def compute_metrics(p):
        preds, labels = p
        preds = np.argmax(preds, axis=2)
        true_p = [[id2label[a] for a, b in zip(pr, la) if b != -100] for pr, la in zip(preds, labels)]
        true_l = [[id2label[b] for a, b in zip(pr, la) if b != -100] for pr, la in zip(preds, labels)]
        return {
            "Precision": precision_score(true_l, true_p, mode="strict", scheme=IOB2),
            "Recall":    recall_score(true_l, true_p, mode="strict", scheme=IOB2),
            "F1_Score":  f1_score(true_l, true_p, mode="strict", scheme=IOB2),
        }
    return compute_metrics

# ---------- 3. Load best checkpoint properly (from_pretrained fixes the gamma/beta names) ----------
best_model = AutoModelForTokenClassification.from_pretrained(best_path).to(device)

trainer = Trainer(
    model=best_model,
    args=TrainingArguments(output_dir=os.path.join(BASE, "models", "tmp_eval"), per_device_eval_batch_size=16, report_to="none"),
    data_collator=DataCollatorForTokenClassification(tokenizer),
    processing_class=tokenizer,
    compute_metrics=get_compute_metrics(id2knowledge),
)

# ---------- 4. Sanity check on validation ----------
val_f1 = trainer.evaluate(val_tok)["eval_F1_Score"]
print(f"\nVal F1 of reloaded model: {val_f1:.4f}   (should match best val F1 {state['best_metric']:.4f})")
if abs(val_f1 - state["best_metric"]) > 0.001:
    print("WARNING: does not match - stop and send this output before using the test number.")

# ---------- 5. Test score ----------
pred = trainer.predict(test_tok)
res = get_compute_metrics(id2knowledge)((pred.predictions, pred.label_ids))
print(f"\nBERT Knowledge TEST (strict IOB2): "
      f"P={res['Precision']:.4f}  R={res['Recall']:.4f}  F1={res['F1_Score']:.4f}")
print("Previous (possibly mixed) test F1 was 0.6041")

# ---------- 6. Replace the Knowledge row in the results file ----------
new_row = pd.DataFrame([{"Model": "Bert (Finetuned Standard)", "Entity": "Knowledge",
                         "Precision": round(res["Precision"], 4),
                         "Recall": round(res["Recall"], 4),
                         "F1_Score": round(res["F1_Score"], 4)}])
if os.path.exists(RESULTS_PATH):
    out = pd.read_csv(RESULTS_PATH)
    out = out[out["Entity"].str.lower() != "knowledge"]       # drop old knowledge row(s)
    out = pd.concat([out, new_row], ignore_index=True)
else:
    out = new_row
out.to_csv(RESULTS_PATH, index=False)
print(f"\nSaved to {RESULTS_PATH}:")
print(out)
