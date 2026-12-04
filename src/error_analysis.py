import os, re, json, random
from collections import Counter
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))   # = project root
DATA_PATH = os.path.join(BASE, "data", "df_cleaned.parquet")
OUT_DIR = os.path.join(BASE, "results")
MODEL_NAME = "roberta-base"
ENTITIES = {"Skill": "tags_skill", "Knowledge": "tags_knowledge"}
N_EXAMPLES = 3       
random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available() else "cpu")
print("device:", device)

df = pd.read_parquet(DATA_PATH)
test = df[df["split"] == "test"].reset_index(drop=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, add_prefix_space = True)

def best_checkpoint(model_dir):
    ckpts = [d for d in os.listdir(model_dir) if re.fullmatch(r"checkpoint-\d+", d)]
    last = max(ckpts, key=lambda d: int(d.split("-")[1]))
    with open(os.path.join(model_dir, last, "trainer_state.json")) as f:
        state = json.load(f)
    return os.path.join(model_dir, os.path.basename(state["best_model_checkpoint"]))

def get_spans(tags):
    """Turn word-level B/I/O tags into a set of (start, end) spans, end inclusive.
    An I that follows O is treated as the start of a new span."""
    spans, start = [], None
    for i, t in enumerate(list(tags) + ["O"]):
        if t == "B" or (t == "I" and start is None):
            if start is not None:
                spans.append((start, i - 1))
            start = i
        elif t == "O":
            if start is not None:
                spans.append((start, i - 1))
            start = None
    return set(spans)

def overlaps(a, b):
    return a[0] <= b[1] and b[0] <= a[1]

def predict_words(model, id2label, sentences, batch_size=32):
    """One predicted tag per WORD (taken from the word's first subword).
    Returns None for sentences longer than 512 subwords (skipped here)."""
    preds = []
    for i in range(0, len(sentences), batch_size):
        batch = [list(s) for s in sentences[i:i + batch_size]]
        enc = tokenizer(batch, is_split_into_words=True, truncation=True, max_length=512,
                        padding=True, return_tensors="pt")
        with torch.no_grad():
            logits = model(**{k: v.to(device) for k, v in enc.items()}).logits
        ids = logits.argmax(-1).cpu().numpy()
        for b, words in enumerate(batch):
            word_ids = enc.word_ids(batch_index=b)
            tags, seen = ["O"] * len(words), set()
            for pos, w in enumerate(word_ids):
                if w is not None and w not in seen:
                    seen.add(w)
                    tags[w] = id2label[int(ids[b][pos])]
            preds.append(tags if len(seen) == len(words) else None)   # None = truncated
    return preds

def show(words, span):
    return " ".join(words[span[0]:span[1] + 1])

summary_rows = []
for entity, col in ENTITIES.items():
    model_dir = os.path.join(BASE, "models", f"{MODEL_NAME}_{entity}")
    ckpt = best_checkpoint(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(ckpt).to(device).eval()
    id2label = model.config.id2label
    print(f"\n{'=' * 70}\n{entity.upper()}  (checkpoint: {os.path.basename(ckpt)})\n{'=' * 70}")

    preds = predict_words(model, id2label, test["tokens"].tolist())

    counts = Counter()
    boundary_kind = Counter()
    by_len = Counter(); by_len_found = Counter()
    examples = {"correct": [], "boundary": [], "missed": [], "false_alarm": []}
    skipped = 0

    for words, gold_tags, pred_tags in zip(test["tokens"], test[col], preds):
        if pred_tags is None:
            skipped += 1
            continue
        words = list(words)
        gold, pred = get_spans(gold_tags), get_spans(pred_tags)

        for g in gold:
            L = g[1] - g[0] + 1
            bucket = "1" if L == 1 else "2-3" if L <= 3 else "4-6" if L <= 6 else "7+"
            by_len[bucket] += 1
            if g in pred:
                counts["correct"] += 1; by_len_found[bucket] += 1
                examples["correct"].append((words, g, None))
            else:
                hits = [p for p in pred if overlaps(p, g)]
                if hits:
                    p = hits[0]
                    counts["boundary"] += 1
                    if p[0] >= g[0] and p[1] <= g[1]:
                        boundary_kind["too short (inside the true phrase)"] += 1
                    elif p[0] <= g[0] and p[1] >= g[1]:
                        boundary_kind["too long (covers the true phrase + extra)"] += 1
                    else:
                        boundary_kind["shifted (partly overlapping)"] += 1
                    examples["boundary"].append((words, g, p))
                else:
                    counts["missed"] += 1
                    examples["missed"].append((words, g, None))
        for p in pred:
            if p not in gold and not any(overlaps(p, g) for g in gold):
                counts["false_alarm"] += 1
                examples["false_alarm"].append((words, None, p))

    total_gold = counts["correct"] + counts["boundary"] + counts["missed"]
    print(f"Sentences skipped (longer than 512 subwords): {skipped}")
    print(f"True phrases in test: {total_gold}")
    print(f"  Exactly correct : {counts['correct']:5d}  ({counts['correct'] / total_gold:.1%})")
    print(f"  Boundary error  : {counts['boundary']:5d}  ({counts['boundary'] / total_gold:.1%})  <- found, but wrong start/end")
    print(f"  Missed entirely : {counts['missed']:5d}  ({counts['missed'] / total_gold:.1%})")
    print(f"False alarms (predicted phrase with no true phrase nearby): {counts['false_alarm']}")
    print("\nBoundary errors by type:")
    for k, v in boundary_kind.most_common():
        print(f"  {k}: {v}")
    print("\nExact-match rate by true phrase length (words):")
    for b in ["1", "2-3", "4-6", "7+"]:
        if by_len[b]:
            print(f"  {b:>4} words: {by_len_found[b]:4d}/{by_len[b]:4d} = {by_len_found[b] / by_len[b]:.1%}")

    for kind in ["boundary", "missed", "false_alarm"]:
        print(f"\n--- Examples: {kind} ---")
        for words, g, p in random.sample(examples[kind], min(N_EXAMPLES, len(examples[kind]))):
            sent = " ".join(words)
            sent = sent if len(sent) < 160 else sent[:157] + "..."
            print(f"  Sentence: {sent}")
            if g: print(f"    TRUE : [{show(words, g)}]")
            if p: print(f"    MODEL: [{show(words, p)}]")

    summary_rows.append({"Entity": entity, "True phrases": total_gold,
                         "Correct": counts["correct"], "Boundary error": counts["boundary"],
                         "Missed": counts["missed"], "False alarms": counts["false_alarm"],
                         **{f"Exact rate {b} words": round(by_len_found[b] / by_len[b], 3)
                            for b in ["1", "2-3", "4-6", "7+"] if by_len[b]}})

out = pd.DataFrame(summary_rows)
os.makedirs(OUT_DIR, exist_ok=True)
out.to_csv(os.path.join(OUT_DIR, "error_analysis_roberta.csv"), index=False)
print(f"\nSaved summary to results/error_analysis_roberta.csv")
print(out.to_string(index=False))

# ---------- Visualization ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"Skill": "#1f77b4", "Knowledge": "#ff7f0e"}   
w = 0.38
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=200)


cats = ["Correct", "Boundary error", "Missed"]
ax = axes[0]
x = np.arange(len(cats))
for i, row in enumerate(summary_rows):
    vals = [row[c] / row["True phrases"] * 100 for c in cats]
    bars = ax.bar(x + (i - 0.5) * (w + 0.02), vals, w, color=COLORS[row["Entity"]], label=row["Entity"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(cats)
ax.set_ylabel("% of true phrases in test set")
ax.set_ylim(0, 80)
ax.set_title("A. What happened to each true phrase (RoBERTa)", fontsize=10, loc="left")


buckets = ["1", "2-3", "4-6", "7+"]
ax = axes[1]
x = np.arange(len(buckets))
for i, row in enumerate(summary_rows):
    vals = [row.get(f"Exact rate {b} words", np.nan) * 100 for b in buckets]
    bars = ax.bar(x + (i - 0.5) * (w + 0.02), vals, w, color=COLORS[row["Entity"]], label=row["Entity"])
    for b, v in zip(bars, vals):
        if not np.isnan(v):
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}%", ha="center", va="bottom", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(["1 word", "2-3 words", "4-6 words", "7+ words"])
ax.set_ylabel("Exact-match rate (%)")
ax.set_ylim(0, 90)
ax.set_title("B. Exact-match rate by true phrase length", fontsize=10, loc="left")

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color="#e5e5e5"); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9)

plt.tight_layout()
fig_dir = os.path.join(BASE, "figures")
os.makedirs(fig_dir, exist_ok=True)
fig_path = os.path.join(fig_dir, "07_error_analysis_roberta.png")
plt.savefig(fig_path)
print(f"Saved chart to {fig_path}")