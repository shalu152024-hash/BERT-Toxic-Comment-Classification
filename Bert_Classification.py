# ============================================================
# Device & Constants
# ============================================================
import pandas as pd
import textwrap
import random
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import time
import datetime
import seaborn as sns
import os
import numpy as np
import torch
import faiss

from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.utils import resample
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (roc_auc_score, precision_score, recall_score,
                              f1_score, confusion_matrix, ConfusionMatrixDisplay,
                              classification_report)
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup


def pad_sequences(sequences, maxlen, dtype="long", value=0, truncating="post", padding="post"):
    padded = np.full((len(sequences), maxlen), fill_value=value, dtype=dtype)
    for i, seq in enumerate(sequences):
        if len(seq) > maxlen:
            if truncating == "post":
                seq = seq[:maxlen]
            else:
                seq = seq[-maxlen:]
        if padding == "post":
            padded[i, :len(seq)] = seq
        else:
            padded[i, maxlen - len(seq):] = seq
    return padded

# ============================================================
# Device & Constants
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ... rest of your code unchanged
# ============================================================
# Device & Constants
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

MAX_LEN            = 128
BERT_EMBEDDING_DIM = 768
BERT_LAST_LAYER    = 12
BATCH_SIZE         = 32
BEST_MODEL_DIR     = './model_best2/'
CHECKPOINT_DIR = './checkpoints/'
PATIENCE           = 50        # early stopping patience
UNFREEZE_N_LAYERS = 2
# ============================================================
# Load & Aggregate Data  (FIX: aggregate BEFORE merge)
# ============================================================
print('Parsing dataset files...')
comments    = pd.read_csv('attack_annotated_comments.tsv', sep='\t', index_col=0)
annotations = pd.read_csv('attack_annotations.tsv', sep='\t')

# Aggregate annotations — one row per comment
annotations_agg = annotations.groupby('rev_id').agg(
    attack_mean      = ('attack', 'mean'),
    num_annotators   = ('attack', 'count'),
    quoting_attack   = ('quoting_attack',   'mean'),
    recipient_attack = ('recipient_attack', 'mean'),
    other_attack     = ('other_attack',     'mean'),
).reset_index()

# Binarize with majority vote
annotations_agg['attack'] = (annotations_agg['attack_mean'] >= 0.5).astype(int)

# Drop ambiguous samples (annotators heavily disagreed)
annotations_agg = annotations_agg[
    annotations_agg['attack_mean'].apply(lambda x: x <= 0.2 or x >= 0.8)
].reset_index(drop=True)

# Merge AFTER aggregation — no duplicates
df = comments.merge(annotations_agg[['rev_id', 'attack']], on='rev_id', how='inner')

# Clean text
df['comment'] = (df['comment']
    .str.replace('NEWLINE_TOKEN', ' ', regex=False)
    .str.replace('TAB_TOKEN',     ' ', regex=False)
    .str.strip()
)

print(f"Total comments after correct merge: {len(df):,}")
print(f"Duplicates: {df.duplicated(subset=['rev_id']).sum()}")
print(f"Class balance:\n{df['attack'].value_counts()}")
print(f"Toxic: {df['attack'].mean()*100:.2f}%")

# ============================================================
# Split using existing split column
# ============================================================
train_comments = df[df['split'] == 'train'].reset_index(drop=True)
val_comments   = df[df['split'] == 'dev'].reset_index(drop=True)
test_comments  = df[df['split'] == 'test'].reset_index(drop=True)

print(f"\nTrain: {len(train_comments):,} | Val: {len(val_comments):,} | Test: {len(test_comments):,}")


# ============================================================
# Keep original train distribution
# ============================================================
print("\nTraining class distribution:")
print(train_comments['attack'].value_counts())
print(f"Toxic: {train_comments['attack'].mean()*100:.1f}%")
# ============================================================
# Tokenizer
# ============================================================
print('\nLoading BERT tokenizer...')
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased', do_lower_case=True)

# ============================================================
# Tokenize & Pad — helper
# ============================================================
def tokenize_and_pad(comments_series, tokenizer, max_len):
    input_ids = []
    for sen in comments_series:
        encoded = tokenizer.encode(
            sen,
            add_special_tokens=True,
            max_length=max_len,
            truncation=True,
        )
        input_ids.append(encoded)
    input_ids = pad_sequences(input_ids, maxlen=max_len, dtype="long",
                               value=0, truncating="post", padding="post")
    attention_masks = [[int(t > 0) for t in seq] for seq in input_ids]
    return input_ids, attention_masks

print("Tokenizing train set...")
train_ids, train_masks_list = tokenize_and_pad(train_comments['comment'], tokenizer, MAX_LEN)
train_labels_np = train_comments['attack'].to_numpy().astype(int)

print("Tokenizing validation set...")
val_ids, val_masks_list = tokenize_and_pad(val_comments['comment'], tokenizer, MAX_LEN)
val_labels_np = val_comments['attack'].to_numpy().astype(int)

print("Tokenizing test set...")
test_ids, test_masks_list = tokenize_and_pad(test_comments['comment'], tokenizer, MAX_LEN)
test_labels_np = test_comments['attack'].to_numpy().astype(int)

# ============================================================
# DataLoaders
# ============================================================
def make_dataloader(ids, masks, labels, batch_size, shuffle=False):
    t_ids    = torch.tensor(ids)
    t_masks  = torch.tensor(masks)
    t_labels = torch.tensor(labels)
    dataset  = TensorDataset(t_ids, t_masks, t_labels)
    sampler  = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
    return DataLoader(dataset, sampler=sampler, batch_size=batch_size)

train_dataloader      = make_dataloader(train_ids, train_masks_list, train_labels_np, BATCH_SIZE, shuffle=True)
validation_dataloader = make_dataloader(val_ids,   val_masks_list,   val_labels_np,   BATCH_SIZE)
test_dataloader       = make_dataloader(test_ids,  test_masks_list,  test_labels_np,  BATCH_SIZE)
# Using label smoothing=0.1 to reduce overconfidence → smooths train loss
# and keeps val loss from spiking
# ============================================================
print("\nTraining set balanced → using CrossEntropyLoss with label_smoothing=0.1")
loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

# ============================================================
# Model — freeze all but last 2 layers
# ============================================================
model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2,
    output_attentions=False,
    output_hidden_states=False,
    hidden_dropout_prob=0.4,              # increased from 0.1
    attention_probs_dropout_prob=0.4,
)

# Freeze entire BERT backbone
for param in model.bert.parameters():
    param.requires_grad = False


# FIX: Step 2 — unfreeze only the last N transformer layers + pooler
total_layers = len(model.bert.encoder.layer)   # 12 for bert-base
for layer in model.bert.encoder.layer[total_layers - UNFREEZE_N_LAYERS:]:
    for param in layer.parameters():
        param.requires_grad = True

for param in model.bert.pooler.parameters():
    param.requires_grad = True
for param in model.classifier.parameters():
    param.requires_grad = True

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
print(f"Trainable params: {trainable:,} / {total:,} ({trainable/total*100:.1f}%)")

model.to(device)

# ============================================================
# Using label smoothing=0.1 to reduce overconfidence → smooths train loss
# and keeps val loss from spiking
# ============================================================
# 3e-4 was causing the head to overfit aggressively in early epochs
# ============================================================
unfrozen_bert_params = [
    p for p in model.bert.parameters() if p.requires_grad
]

optimizer = AdamW([
    {"params": unfrozen_bert_params,              "lr": 2e-5},  # BERT unfrozen layers
    {"params": model.classifier.parameters(),     "lr": 5e-5},  # FIX: was 3e-4, too high
], weight_decay=0.01, eps=1e-8)

epochs      = 50                                 # early stopping will cut this
total_steps = len(train_dataloader) * epochs
warmup_steps = int(0.1 * total_steps)                  # 6% warmup

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,                      # was 0
    num_training_steps=total_steps
)

# ============================================================
# Helper Functions
# ============================================================
def flat_accuracy(preds, labels):
    pred_flat   = np.argmax(preds, axis=1).flatten()
    labels_flat = labels.flatten()
    return np.sum(pred_flat == labels_flat) / len(labels_flat)

def format_time(elapsed):
    return str(datetime.timedelta(seconds=int(round(elapsed))))

def evaluate_on_validation(model, dataloader, device, loss_fn):
    model.eval()
    total_eval_loss     = 0
    total_eval_accuracy = 0
    all_logits          = []
    all_label_ids       = []

    for batch in dataloader:
        b_input_ids  = batch[0].to(device)
        b_input_mask = batch[1].to(device)
        b_labels     = batch[2].to(device)

        with torch.no_grad():
            outputs = model(b_input_ids,
                            token_type_ids=None,
                            attention_mask=b_input_mask)

        logits = outputs.logits
        loss   = loss_fn(logits, b_labels)              # use weighted loss

        total_eval_loss     += loss.item()
        total_eval_accuracy += flat_accuracy(logits.detach().cpu().numpy(),
                                             b_labels.cpu().numpy())
        all_logits.append(logits.detach().cpu().numpy())
        all_label_ids.append(b_labels.cpu().numpy())

    avg_loss      = total_eval_loss     / len(dataloader)
    avg_accuracy  = total_eval_accuracy / len(dataloader)
    all_logits    = np.concatenate(all_logits,    axis=0)
    all_label_ids = np.concatenate(all_label_ids, axis=0)
    return avg_loss, avg_accuracy, all_logits, all_label_ids

# ============================================================
# Training Loop — with Early Stopping & Best-Model Saving
# ============================================================
seed_val = 42
random.seed(seed_val)
np.random.seed(seed_val)
torch.manual_seed(seed_val)
torch.cuda.manual_seed_all(seed_val)

loss_values      = []
val_loss_values  = []
train_acc_values = []
val_acc_values   = []
train_f1_values  = []
val_f1_values    = []

best_val_loss     = float('inf')
best_val_logits   = None
best_val_labels   = None
epochs_no_improve = 0
best_epoch        = 1

os.makedirs(BEST_MODEL_DIR, exist_ok=True)
os.makedirs('./model_save/', exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

for epoch_i in range(epochs):
    print(f"\n{'='*50}")
    print(f"Epoch {epoch_i+1} / {epochs}")
    print('='*50)

    t0         = time.time()
    total_loss = 0
    train_logits_all = []
    train_labels_all = []
    model.train()

    for step, batch in enumerate(train_dataloader):
        if step % 40 == 0 and step != 0:
            print(f"  Batch {step:>5,} of {len(train_dataloader):>5,}. "
                  f"Elapsed: {format_time(time.time()-t0)}")

        b_input_ids  = batch[0].to(device)
        b_input_mask = batch[1].to(device)
        b_labels     = batch[2].to(device)

        model.zero_grad()

        # FIX: use custom weighted loss instead of model's built-in loss
        outputs = model(b_input_ids,
                        token_type_ids=None,
                        attention_mask=b_input_mask)
        logits = outputs.logits
        loss   = loss_fn(logits, b_labels)

        total_loss += loss.item()
        train_logits_all.append(logits.detach().cpu().numpy())
        train_labels_all.append(b_labels.detach().cpu().numpy())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    avg_train_loss = total_loss / len(train_dataloader)
    loss_values.append(avg_train_loss)

    train_logits_epoch = np.concatenate(train_logits_all, axis=0)
    train_labels_epoch = np.concatenate(train_labels_all, axis=0)
    train_preds_epoch  = np.argmax(train_logits_epoch, axis=1)
    train_acc = np.mean(train_preds_epoch == train_labels_epoch)
    train_f1  = f1_score(train_labels_epoch, train_preds_epoch, zero_division=0)
    train_acc_values.append(train_acc)
    train_f1_values.append(train_f1)

    print(f"  Train Loss: {avg_train_loss:.4f} | Acc: {train_acc:.4f} | F1: {train_f1:.4f}")
    print(f"  Epoch time: {format_time(time.time()-t0)}")

    # ── Validation ──────────────────────────────────────────
    print("\n  Running validation...")
    avg_val_loss, avg_val_acc, val_logits_epoch, val_labels_epoch = \
        evaluate_on_validation(model, validation_dataloader, device, loss_fn)

    val_loss_values.append(avg_val_loss)
    val_acc_values.append(avg_val_acc)
    val_preds_epoch = np.argmax(val_logits_epoch, axis=1)
    val_f1 = f1_score(val_labels_epoch, val_preds_epoch, zero_division=0)
    val_f1_values.append(val_f1)

    print(f"  Val   Loss: {avg_val_loss:.4f} | Acc: {avg_val_acc:.4f} | F1: {val_f1:.4f}")
    
    # ============================================================
    # Save Epoch Checkpoint
    # ============================================================
    checkpoint_path = os.path.join(
       CHECKPOINT_DIR,
       f"checkpoint_epoch_{epoch_i+1}.pt"
    )

    torch.save({
       'epoch': epoch_i + 1,
       'model_state_dict': model.state_dict(),
       'optimizer_state_dict': optimizer.state_dict(),
       'scheduler_state_dict': scheduler.state_dict(),
       'train_loss': avg_train_loss,
       'val_loss': avg_val_loss,
       'train_acc': train_acc,
       'val_acc': avg_val_acc,
       'train_f1': train_f1,
       'val_f1': val_f1,
    }, checkpoint_path)

    print(f"  Checkpoint saved: {checkpoint_path}")

    # ── Early Stopping & Save Best ───────────────────────────
    if avg_val_loss < best_val_loss:
        best_val_loss     = avg_val_loss
        best_epoch        = epoch_i + 1
        epochs_no_improve = 0
         # FIX: store val logits from the best epoch for threshold tuning later
        best_val_logits = val_logits_epoch.copy()
        best_val_labels = val_labels_epoch.copy()
        best_model_to_save = model.module if hasattr(model, 'module') else model
        best_model_to_save.save_pretrained(BEST_MODEL_DIR)
        tokenizer.save_pretrained(BEST_MODEL_DIR)
        print(f"  ✔ Best model saved (val loss {best_val_loss:.4f})")
    else:
        epochs_no_improve += 1
        print(f"  No improvement ({epochs_no_improve}/{PATIENCE})")
        if epochs_no_improve >= PATIENCE:
            print("\nEarly stopping triggered!")
            epochs = epoch_i + 1   # trim for plotting
            break

print(f"\nTraining complete. Best epoch: {best_epoch} (val loss {best_val_loss:.4f})")

# ============================================================
# Training Graphs
# ============================================================
sns.set(style='darkgrid')
sns.set(font_scale=1.2)
epochs_range = range(1, len(loss_values) + 1)

for values, title, ylabel, fname in [
    ((loss_values, val_loss_values),       'Loss',     'Loss',    'loss_curve.png'),
    ((train_acc_values, val_acc_values),   'Accuracy', 'Acc',     'accuracy_curve.png'),
    ((train_f1_values,  val_f1_values),    'F1 Score', 'F1',      'f1_curve.png'),
]:
    plt.figure(figsize=(8, 6))
    plt.plot(epochs_range, values[0], 'b-o', lw=2, ms=7, label=f'Train {ylabel}')
    plt.plot(epochs_range, values[1], 'r-o', lw=2, ms=7, label=f'Val {ylabel}')
    plt.title(title, fontsize=13)
    plt.xlabel('Epoch'); plt.ylabel(ylabel)
    if ylabel != 'Loss':
        plt.ylim(0, 1.05)
    plt.legend(); plt.grid(True)
    plt.savefig(f'./model_save/{fname}', dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved: ./model_save/{fname}")

from sklearn.metrics import precision_recall_curve

# Use validation logits (from your evaluate_on_validation function)
# 1. Convert logits to probabilities
best_val_probs = torch.softmax(torch.tensor(best_val_logits), dim=1).numpy()[:, 1]

# 2. Find precision and recall at every possible threshold
precision, recall, thresholds = precision_recall_curve(best_val_labels, best_val_probs)

# 3. Calculate F1 score for every threshold
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)

# 4. Pick the threshold that gives the highest F1
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]

print(f"The best threshold based on validation data is: {best_threshold:.4f}")

# Update your threshold variable
threshold = best_threshold



# ============================================================
# Test Set Evaluation — load best model
# ============================================================
print(f'\nLoading best model from {BEST_MODEL_DIR}...')
best_model = BertForSequenceClassification.from_pretrained(
    BEST_MODEL_DIR, output_hidden_states=False)
best_model.to(device)
best_model.eval()

print(f'Predicting on {len(test_ids):,} test samples...')
predictions_list = []
true_labels_list = []

for batch in test_dataloader:
    batch = tuple(t.to(device) for t in batch)
    b_input_ids, b_input_mask, b_labels = batch
    with torch.no_grad():
        outputs = best_model(b_input_ids, token_type_ids=None,
                             attention_mask=b_input_mask)
    predictions_list.append(outputs.logits.detach().cpu().numpy())
    true_labels_list.append(b_labels.cpu().numpy())

predictions = np.concatenate(predictions_list, axis=0)
true_labels = np.concatenate(true_labels_list,  axis=0)

# Convert logits to probabilities
probs = torch.softmax(
    torch.tensor(predictions),
    dim=1
).numpy()[:, 1]
pred_labels = (probs >= best_threshold).astype(int)



# ============================================================
# Precision-Recall Curves
# ============================================================
from sklearn.metrics import precision_recall_curve, average_precision_score

precision_vals, recall_vals, thresholds = precision_recall_curve(
    true_labels,
    probs
)

ap_score = average_precision_score(true_labels, probs)

plt.figure(figsize=(8,6))
plt.plot(recall_vals, precision_vals,
         color='darkorange',
         lw=2,
         label=f'AP = {ap_score:.4f}')

plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.grid(True)
plt.legend()
plt.savefig('./model_save/precision_recall_curve.png',
            dpi=150,
            bbox_inches='tight')
plt.show()

precision_vals, recall_vals, thresholds = precision_recall_curve(
    true_labels,
    probs
)

plt.figure(figsize=(10, 6))

plt.plot(
    thresholds,
    precision_vals[:-1],
    label='Precision',
    color='blue',
    linewidth=2
)

plt.plot(
    thresholds,
    recall_vals[:-1],
    label='Recall',
    color='green',
    linewidth=2
)

plt.axvline(
    x=best_threshold,
    color='red',
    linestyle='--',
    label=f'Best Threshold = {best_threshold:.4f}'
)

plt.xlabel('Threshold')
plt.ylabel('Score')
plt.title('Precision and Recall vs Threshold')
plt.ylim([0, 1.05])
plt.grid(True)
plt.legend()

plt.savefig('./model_save/precision_recall_threshold_curve.png',
            dpi=150,
            bbox_inches='tight')
plt.show()

precision_vals, recall_vals, thresholds = precision_recall_curve(
    true_labels,
    probs
)

f1_scores = (
    2 * precision_vals[:-1] * recall_vals[:-1]
    / (precision_vals[:-1] + recall_vals[:-1] + 1e-10)
)

best_idx = np.argmax(f1_scores)

plt.figure(figsize=(10, 6))

plt.plot(
    thresholds,
    f1_scores,
    color='purple',
    linewidth=2,
    label='F1 Score'
)

plt.scatter(
    thresholds[best_idx],
    f1_scores[best_idx],
    color='red',
    s=80,
    label=f'Best F1 = {f1_scores[best_idx]:.4f}'
)

plt.xlabel('Threshold')
plt.ylabel('F1 Score')
plt.title('F1 Score vs Threshold')
plt.grid(True)
plt.legend()

plt.savefig('./model_save/f1_threshold_curve.png',
            dpi=150,
            bbox_inches='tight')
plt.show()


# ============================================================
# Metrics
# ============================================================
auc       = roc_auc_score(true_labels, probs)
precision = precision_score(true_labels, pred_labels, zero_division=0)
recall    = recall_score(true_labels, pred_labels,    zero_division=0)
f1        = f1_score(true_labels, pred_labels,        zero_division=0)

print('\n========== Test Set Metrics ==========')
print(f'ROC AUC:   {auc:.4f}')
print(f'Precision: {precision:.4f}')
print(f'Recall:    {recall:.4f}')
print(f'F1 Score:  {f1:.4f}')
print('======================================')
print('\nClassification Report:')
print(classification_report(true_labels, pred_labels,
                             target_names=['Non-toxic', 'Toxic']))

# ============================================================
# Metrics Plot + Confusion Matrix
# ============================================================
fig = plt.figure(figsize=(16, 6))
gs  = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)

ax1 = fig.add_subplot(gs[0])
metric_names  = ['Precision', 'Recall', 'F1 Score']
metric_values = [precision, recall, f1]
bar_colors    = ['#4C72B0', '#55A868', '#C44E52']
bars = ax1.bar(metric_names, metric_values, color=bar_colors,
               width=0.45, edgecolor='white', linewidth=0.8)
for bar, val in zip(bars, metric_values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.012,
             f'{val:.4f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
ax1.set_ylim(0, 1.12)
ax1.set_ylabel('Score', fontsize=12)
ax1.set_title(f'Precision / Recall / F1\n(ROC AUC = {auc:.4f})', fontsize=13)
ax1.axhline(y=1.0, color='gray', linestyle='--', lw=0.8, alpha=0.6)
sns.despine(ax=ax1)

ax2 = fig.add_subplot(gs[1])
cm  = confusion_matrix(true_labels, pred_labels)
disp = ConfusionMatrixDisplay(cm, display_labels=['Non-toxic', 'Toxic'])
disp.plot(ax=ax2, colorbar=False, cmap='Blues')
ax2.set_title('Confusion Matrix', fontsize=13)

plt.savefig('./model_save/metrics_plot.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# Save Final Model
# ============================================================
print("Saving final model to ./model_save/")
model_to_save = model.module if hasattr(model, 'module') else model
model_to_save.save_pretrained('./model_save/')
tokenizer.save_pretrained('./model_save/')

# ============================================================
# Reload Best Model for Embeddings
# ============================================================
model = BertForSequenceClassification.from_pretrained(
    BEST_MODEL_DIR, output_hidden_states=True)
tokenizer = BertTokenizer.from_pretrained(BEST_MODEL_DIR, local_files_only=True)
model.to(device)

# ============================================================
# Embedding Function
# ============================================================
def text_to_embedding(tokenizer, model, in_text):
    input_ids = tokenizer.encode(
        in_text, add_special_tokens=True,
        max_length=MAX_LEN, truncation=True,
    )
    input_ids = pad_sequences([input_ids], maxlen=MAX_LEN, dtype="long",
                               truncating="post", padding="post")[0]
    attn_mask = [int(i > 0) for i in input_ids]

    input_ids = torch.tensor(input_ids).unsqueeze(0).to(device)
    attn_mask = torch.tensor(attn_mask).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        outputs = model(input_ids=input_ids, token_type_ids=None,
                        attention_mask=attn_mask)

    return outputs.hidden_states[BERT_LAST_LAYER][0][0].detach().cpu().numpy()

# ============================================================
# Generate All Embeddings
# ============================================================
t0           = time.time()
embeddings   = []
num_comments = len(df)
wrapper      = textwrap.TextWrapper(width=80)
print(f'Generating embeddings for {num_comments:,} comments...')

for row_num, (_, row) in enumerate(df.iterrows()):
    if row_num % 2000 == 0 and row_num != 0:
        elapsed      = format_time(time.time() - t0)
        rows_per_sec = (time.time() - t0) / row_num
        remaining    = format_time(rows_per_sec * (num_comments - row_num))
        print(f'  {row_num:>7,} of {num_comments:>7,}. '
              f'Elapsed: {elapsed}. Remaining: {remaining}')
    embeddings.append(text_to_embedding(tokenizer, model, row.comment))

vecs = np.stack(embeddings)
print(f'Embeddings shape: {vecs.shape}')

np.save('./model_save/embeddings.npy', vecs)
print("Saved: ./model_save/embeddings.npy")

# ============================================================
# FAISS Index & Similarity Search
# ============================================================
faiss_index = faiss.IndexFlatL2(vecs.shape[1])
print(f'GPUs available: {faiss.get_num_gpus()}')
faiss_index.add(vecs)
print(f'Index built in {time.time()-t0:.2f}s')

query_text = "This article really needs more citations."
query_vec  = text_to_embedding(tokenizer, model, query_text)
D, I       = faiss_index.search(query_vec.reshape(1, BERT_EMBEDDING_DIM), k=5)

print('\n==== Top 5 Similar Comments ====')
for i in range(I.shape[1]):
    result_i = I[0, i]
    text     = df.iloc[result_i].comment
    print(f'Comment #{result_i:,} | L2 Distance: {D[0,i]:.2f}')
    print(wrapper.fill(f'"{text}"'))
    print()
