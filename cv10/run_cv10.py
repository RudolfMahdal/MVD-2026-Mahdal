import json
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt
import pandas as pd
from tqdm.auto import tqdm

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}", flush=True)

# --- DATA ---
imdb = load_dataset("stanfordnlp/imdb", split="train").shuffle(seed=42).select(range(1000))
en_text, en_label = list(imdb["text"]), list(imdb["label"])

csfd = load_dataset("fewshot-goes-multilingual/cs_csfd-movie-reviews")
cs_unlabeled = list(csfd["train"].shuffle(seed=42).select(range(5000))["comment"])

def binarni(split):
    d = csfd[split].filter(lambda r: r["rating_int"] in (0, 1, 4, 5))
    return list(d["comment"]), [int(r >= 4) for r in d["rating_int"]]

dev_text, dev_label = binarni("validation")
dev_text, dev_label = dev_text[:500], dev_label[:500]
test_text, test_label = binarni("test")

# --- POMOCNÉ FUNKCE ---
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train(name, texty, popisky, epochs, lr, batch_size, seed, return_losses=False):
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2).to(device)

    def collate(batch):
        texts, labels = zip(*batch)
        enc = tok(list(texts), padding=True, truncation=True, max_length=512, return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"], torch.tensor(labels, dtype=torch.long)

    loader = DataLoader(list(zip(texty, popisky)), batch_size=batch_size, shuffle=True, collate_fn=collate)
    steps = len(loader) * epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)

    epoch_losses = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for ids, mask, y in tqdm(loader, desc=f"{name.split('/')[-1]} s={seed} ep={epoch+1}/{epochs}", disable=True):
            out = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=y.to(device))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += out.loss.item()
        epoch_losses.append(total_loss / len(loader))

    if return_losses:
        return tok, model, epoch_losses
    return tok, model

def predict_probs(tok, model, texty, batch_size=64):
    model.eval()
    all_probs = []
    with torch.no_grad():
        for i in range(0, len(texty), batch_size):
            batch_texts = texty[i:i + batch_size]
            enc = tok(batch_texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            probs = F.softmax(out.logits, dim=1).cpu().numpy()
            all_probs.append(probs)
    return np.vstack(all_probs)

def evaluate(tok, model, texty, popisky):
    probs = predict_probs(tok, model, texty)
    preds = probs.argmax(axis=1).tolist()
    return accuracy_score(popisky, preds), f1_score(popisky, preds, average="weighted")

def count_params(model):
    return sum(p.numel() for p in model.parameters())

results = {}
SEEDS = [42, 123, 456]
ELECTRA_NAME = "AILabTUL/mELECTRA"
TEACHER_NAME = "intfloat/multilingual-e5-small"

# --- ÚLOHA 1 ---
print("=== ÚLOHA 1: Hledání LR ===", flush=True)
lrs_to_try = [2e-5, 1e-4, 3e-4, 5e-4]
lr_losses, lr_dev_f1 = {}, {}

for lr in lrs_to_try:
    tok, model, losses = train(ELECTRA_NAME, en_text, en_label, epochs=10, lr=lr, batch_size=16, seed=42, return_losses=True)
    _, f1_dev = evaluate(tok, model, dev_text, dev_label)
    lr_losses[str(lr)] = losses
    lr_dev_f1[lr] = f1_dev
    print(f"LR={lr}: konecny loss={losses[-1]:.4f}, dev F1={f1_dev:.4f}", flush=True)
    del model
    torch.cuda.empty_cache()

plt.figure(figsize=(8, 5))
for lr_str, losses in lr_losses.items():
    plt.plot(range(1, len(losses) + 1), losses, marker="o", label=f"lr={lr_str}")
plt.xlabel("Epocha")
plt.ylabel("Průměrný trénovací loss")
plt.title("Úloha 1: Trénovací loss mELECTRA")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("uloha1_loss.png", dpi=150)

best_lr = max(lr_dev_f1, key=lr_dev_f1.get)
print(f"Nejlepsi LR: {best_lr}", flush=True)

u1_dev, u1_test = [], []
for seed in SEEDS:
    tok, model = train(ELECTRA_NAME, en_text, en_label, epochs=10, lr=best_lr, batch_size=16, seed=seed)
    electra_params = count_params(model)
    u1_dev.append(evaluate(tok, model, dev_text, dev_label)[1])
    u1_test.append(evaluate(tok, model, test_text, test_label)[1])
    del model
    torch.cuda.empty_cache()

results["uloha1"] = {"best_lr": best_lr, "lr_losses": lr_losses, "params": electra_params, "dev_f1": u1_dev, "test_f1": u1_test}
print(f"U1 Test F1: {np.mean(u1_test):.4f} {u1_test}", flush=True)

# --- ÚLOHA 2 ---
print("=== ÚLOHA 2: Učitel e5-small ===", flush=True)
u2_dev, u2_test, teacher_probs = [], [], []
for seed in SEEDS:
    tok_t, model_t = train(TEACHER_NAME, en_text, en_label, epochs=5, lr=5e-5, batch_size=16, seed=seed)
    teacher_params = count_params(model_t)
    u2_dev.append(evaluate(tok_t, model_t, dev_text, dev_label)[1])
    u2_test.append(evaluate(tok_t, model_t, test_text, test_label)[1])
    teacher_probs.append(predict_probs(tok_t, model_t, cs_unlabeled, batch_size=64))
    del model_t
    torch.cuda.empty_cache()

weak_labels = teacher_probs[0].argmax(axis=1).tolist()
pos_ratio = float(np.mean(weak_labels))
results["uloha2"] = {"params": teacher_params, "dev_f1": u2_dev, "test_f1": u2_test, "pos_ratio": pos_ratio}
print(f"U2 Test F1: {np.mean(u2_test):.4f} {u2_test} | Podil pozitivnich: {pos_ratio:.4f}", flush=True)

# --- ÚLOHA 3 ---
print("=== ÚLOHA 3: Student mELECTRA na slabých popiscích ===", flush=True)
u3_dev, u3_test = [], []
for seed in SEEDS:
    tok, model = train(ELECTRA_NAME, cs_unlabeled, weak_labels, epochs=8, lr=best_lr, batch_size=32, seed=seed)
    u3_dev.append(evaluate(tok, model, dev_text, dev_label)[1])
    u3_test.append(evaluate(tok, model, test_text, test_label)[1])
    del model
    torch.cuda.empty_cache()

results["uloha3"] = {"params": electra_params, "dev_f1": u3_dev, "test_f1": u3_test}
print(f"U3 Test F1: {np.mean(u3_test):.4f} {u3_test}", flush=True)

# --- BONUS ---
print("=== BONUS: Silný učitel + filtrace jistoty ===", flush=True)
STRONG_TEACHER = "intfloat/multilingual-e5-large"
strong_probs = []
for seed in SEEDS:
    tok_st, model_st = train(STRONG_TEACHER, en_text, en_label, epochs=4, lr=2e-5, batch_size=16, seed=seed)
    strong_probs.append(predict_probs(tok_st, model_st, cs_unlabeled, batch_size=32))
    del model_st
    torch.cuda.empty_cache()

avg_probs = np.mean(strong_probs, axis=0)
confidences = np.max(avg_probs, axis=1)
pseudo_labels = np.argmax(avg_probs, axis=1)

mask = confidences >= 0.85
bonus_texts = en_text + [t for t, m in zip(cs_unlabeled, mask) if m]
bonus_labels = en_label + [int(l) for l, m in zip(pseudo_labels, mask) if m]

b_dev, b_test = [], []
for seed in SEEDS:
    tok_b, model_b = train(ELECTRA_NAME, bonus_texts, bonus_labels, epochs=8, lr=2e-4, batch_size=32, seed=seed)
    b_dev.append(evaluate(tok_b, model_b, dev_text, dev_label)[1])
    b_test.append(evaluate(tok_b, model_b, test_text, test_label)[1])
    del model_b
    torch.cuda.empty_cache()

results["bonus"] = {"filtered_count": int(mask.sum()), "dev_f1": b_dev, "test_f1": b_test}
print(f"BONUS Test F1: {np.mean(b_test):.4f} {b_test}", flush=True)

with open("vysledky_cv10.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print("Hotovo! Vysledky ulozeny do vysledky_cv10.json a uloha1_loss.png.", flush=True)
