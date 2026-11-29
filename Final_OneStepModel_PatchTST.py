# -*- coding: utf-8 -*-
"""
Baselines (No external repos):
- PatchTST (channel-independent, patch embedding + Transformer)
- Informer-lite (encoder distilling + decoder cross-attention)

Data/training pipeline matches your PMTNet:
- Read 202107.xlsx, columns = EXO_FEATS + [TARGET_TAG]
- Chronological split 70/15/15
- Standardize on train only
- Predict t -> t+1 (absolute). Set PREDICT_DELTA=True to switch to delta target.
- Warmup + cosine LR, early stopping, AMP for A100
"""

import os, sys, math, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ========== Reproducibility & Speed ==========
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = True  # A100 建议开启

# ========== Config ==========
DATA_XLSX   = "202107.xlsx"
TARGET_TAG  = "TE14103.PV"
EXO_FEATS   = ["2M106_03.PV", "M1420Z_AI2.PV", "PIT14102.PV"]  # 4个特征（可含 past target 见下）
INCLUDE_TARGET_HISTORY = True          # 把历史目标加入输入特征（不会泄露未来）

WINDOW      = 60                       # 过去 60 分钟
BATCH_SIZE  = 64
EPOCHS      = 200
BASE_LR     = 2e-3
WARMUP_EPOCHS = 5
WEIGHT_DECAY = 1e-4
PATIENCE    = 20
CKPT_DIR    = "ckpts_noext_baselines"; os.makedirs(CKPT_DIR, exist_ok=True)
PREDICT_DELTA = False                  # False=直接预测 y[t+1]；True=预测 Δy 并重构

# ----------------- Utils -----------------
def cosine_warmup_lr(optimizer, base_lr, epoch, warmup_epochs, total_epochs):
    if epoch < warmup_epochs:
        lr = base_lr * float(epoch + 1) / float(warmup_epochs)
    else:
        t = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        lr = 0.5 * base_lr * (1 + math.cos(math.pi * t))
    for pg in optimizer.param_groups: pg["lr"] = lr
    return lr

# ----------------- 1) Load & tidy -----------------
df_raw = pd.read_excel(DATA_XLSX)

def promote_header_if_needed(df):
    row0 = df.iloc[0].astype(str).str.upper().tolist()
    if any(tok in " ".join(row0) for tok in ["PV","TE","PT","PIT","AIA","M","TIME","时间"]):
        new_df = df.iloc[1:].copy(); new_df.columns = df.iloc[0]; new_df.reset_index(drop=True, inplace=True)
        return new_df
    return df.copy()

df = promote_header_if_needed(df_raw)
# 时间列
time_col = None
for c in df.columns:
    if c in ["时间","Time","time","timestamp","Timestamp","Datetime","datetime"]: time_col = c; break
if time_col is None: raise ValueError("未找到时间列（例如 时间/Time/timestamp）")

df = df.rename(columns={time_col: "时间"})
df["时间"] = pd.to_datetime(df["时间"], errors="coerce")
df = df.dropna(subset=["时间"]).sort_values("时间").set_index("时间")
# 数值化
for c in df.columns: df[c] = pd.to_numeric(df[c], errors="coerce")

use_cols = EXO_FEATS + [TARGET_TAG]
for c in use_cols:
    if c not in df.columns: raise ValueError(f"缺失列: {c}")
df = df[use_cols].dropna()

# ----------------- 2) Build sequences -----------------
if INCLUDE_TARGET_HISTORY:
    X_all = np.concatenate([df[EXO_FEATS].values, df[[TARGET_TAG]].values], axis=1)  # [N, F+1]
else:
    X_all = df[EXO_FEATS].values
y_all = df[TARGET_TAG].values.reshape(-1,1).astype(np.float32)

def make_sequences(X, y, window, predict_delta=False):
    X_seq, y_seq, y_curr = [], [], []
    for t in range(window, len(X)-1):
        X_seq.append(X[t-window:t])                    # [window, F]
        y_seq.append((y[t+1] - y[t]) if predict_delta else y[t+1])  # Δy 或 绝对
        y_curr.append(y[t])                            # 仅 Δy 模式复原需要
    return (np.asarray(X_seq, dtype=np.float32),
            np.asarray(y_seq, dtype=np.float32),
            np.asarray(y_curr, dtype=np.float32))

X_seq, y_seq, y_curr = make_sequences(X_all.astype(np.float32), y_all, WINDOW, predict_delta=PREDICT_DELTA)

N = len(X_seq)
n_train = int(N * 0.70); n_val = int(N * 0.15); n_test = N - n_train - n_val
X_train, y_train, ycurr_train = X_seq[:n_train],             y_seq[:n_train],             y_curr[:n_train]
X_val,   y_val,   ycurr_val   = X_seq[n_train:n_train+n_val],y_seq[n_train:n_train+n_val],y_curr[n_train:n_train+n_val]
X_test,  y_test,  ycurr_test  = X_seq[n_train+n_val:],       y_seq[n_train+n_val:],       y_curr[n_train+n_val:]

# ----------------- 3) Scaling -----------------
sx = StandardScaler()
sx.fit(X_train.reshape(-1, X_train.shape[-1]))
def transform_X(X):
    shp=X.shape; X2=X.reshape(-1, shp[-1]); X2=sx.transform(X2); return X2.reshape(shp)
X_train_s, X_val_s, X_test_s = transform_X(X_train), transform_X(X_val), transform_X(X_test)

sy = StandardScaler()
y_train_s = sy.fit_transform(y_train)
y_val_s   = sy.transform(y_val)
y_test_s  = sy.transform(y_test)

def make_loader(X, y, batch=64, shuffle=False):
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                       torch.tensor(y, dtype=torch.float32))
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, drop_last=False,
                      pin_memory=True, num_workers=4, persistent_workers=True)

train_loader = make_loader(X_train_s, y_train_s, batch=BATCH_SIZE, shuffle=True)
val_loader   = make_loader(X_val_s,   y_val_s,   batch=BATCH_SIZE, shuffle=False)

# ----------------- 4) PatchTST (no external) -----------------
class LearnablePE(nn.Module):
    def __init__(self, num_tokens, d_model):
        super().__init__()
        self.pe = nn.Parameter(torch.randn(1, num_tokens, d_model))
    def forward(self, x):   # x: [B, P, d]
        return x + self.pe[:, :x.size(1), :]

class VarAttentionPool(nn.Module):
    """Across-variable attention pooling: [B,F,d] -> [B,d]"""
    def __init__(self, d):
        super().__init__()
        self.score = nn.Linear(d, 1)
    def forward(self, h):   # h: [B,F,d]
        a = torch.softmax(self.score(h).squeeze(-1), dim=1)   # [B,F]
        return torch.sum(h * a.unsqueeze(-1), dim=1)          # [B,d]

class PatchTST_Baseline(nn.Module):
    """
    Channel-independent PatchTST:
    - Patch Embedding by grouped Conv1d (kernel=stride=patch_len)
    - Transformer over patch tokens (per variable, batched via [B*F, P, d])
    - Across-variable attention pooling -> scalar head
    """
    def __init__(self, input_dim, seq_len, patch_len=6, d_model=256, n_heads=4,
                 n_layers=3, d_ff=512, dropout=0.1, pe_learnable=True):
        super().__init__()
        assert seq_len % patch_len == 0
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.num_patches = seq_len // patch_len
        self.d_model = d_model

        # Patch embedding: [B,T,F] -> [B,F,P,d]
        # trick: grouped Conv1d over time with out_channels=F*d_model
        self.patch_conv = nn.Conv1d(in_channels=input_dim, out_channels=input_dim*d_model,
                                    kernel_size=patch_len, stride=patch_len,
                                    groups=input_dim, bias=True)
        self.dropout = nn.Dropout(dropout)

        # per-variable Transformer over P tokens
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads,
                                               dim_feedforward=d_ff, dropout=dropout,
                                               batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        self.pe = LearnablePE(self.num_patches, d_model) if pe_learnable else nn.Identity()

        # Across-variable pooling + head
        self.var_pool = VarAttentionPool(d_model)
        self.head = nn.Sequential(nn.LayerNorm(d_model),
                                  nn.Linear(d_model, 1))

    def forward(self, x):  # x: [B,T,F], scaled
        B,T,F = x.shape
        x = x.permute(0,2,1)                            # [B,F,T]
        z = self.patch_conv(x)                          # [B, F*d, P]
        z = z.view(B, F, self.d_model, self.num_patches).permute(0,1,3,2)  # [B,F,P,d]
        z = self.dropout(z)

        # merge variables into batch: [B*F, P, d]
        z = z.reshape(B*F, self.num_patches, self.d_model)
        z = self.pe(z)                                  # +PE
        z = self.encoder(z)                             # [B*F,P,d]
        h = z[:, -1, :].view(B, F, self.d_model)        # last token per var -> [B,F,d]

        g = self.var_pool(h)                            # [B,d]
        y = self.head(g)                                # [B,1]
        return y

# ----------------- 5) Informer-lite（带蒸馏的 Encoder-Decoder） -----------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-(math.log(10000.0)/d_model)))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))  # [1, L, d]
    def forward(self, x):   # [B, L, d]
        return x + self.pe[:, :x.size(1), :]

class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(d_ff, d_model))
        self.norm1 = nn.LayerNorm(d_model); self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):   # x: [B,L,d]
        x2, _ = self.self_attn(x, x, x, need_weights=False)
        x = self.norm1(x + self.drop(x2))
        x2 = self.ff(x)
        x = self.norm2(x + self.drop(x2))
        return x

class DistillConv(nn.Module):
    """ 1D conv + stride=2 下采样 token 序列，模拟 Informer 的 distilling """
    def __init__(self, d_model, dropout):
        super().__init__()
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1)
        self.act = nn.GELU(); self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
    def forward(self, x):  # [B,L,d]
        z = x.transpose(1,2)               # [B,d,L]
        z = self.conv(z)                   # [B,d,L//2]
        z = self.act(z); z = self.drop(z)
        z = z.transpose(1,2)               # [B,L//2,d]
        return self.norm(z)

class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(d_ff, d_model))
        self.norm1 = nn.LayerNorm(d_model); self.norm2 = nn.LayerNorm(d_model); self.norm3 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
    def forward(self, tgt, memory):  # tgt: [B,Ld,d], memory: [B,Le,d]
        t2, _ = self.self_attn(tgt, tgt, tgt, need_weights=False)
        tgt = self.norm1(tgt + self.drop(t2))
        t2, _ = self.cross_attn(tgt, memory, memory, need_weights=False)
        tgt = self.norm2(tgt + self.drop(t2))
        t2 = self.ff(tgt)
        tgt = self.norm3(tgt + self.drop(t2))
        return tgt

class InformerLite(nn.Module):
    """
    Informer 风格：
    - Encoder: 多层 Transformer encoder + 每层后 DistillConv 下采样 token
    - Decoder: 1~2 层 Transformer decoder（自注意力 + 交叉注意力）
    - 单步预测：取 decoder 最后一步 token 过线性头 -> 标量
    """
    def __init__(self, input_dim, d_model=256, n_heads=4, e_layers=2, d_layers=1,
                 d_ff=512, dropout=0.1, seq_len=60, label_len=30, pred_len=1,
                 use_sinusoidal_pe=True):
        super().__init__()
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.label_len = label_len
        self.pred_len = pred_len

        self.enc_in = nn.Linear(input_dim, d_model)
        self.dec_in = nn.Linear(input_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model) if use_sinusoidal_pe else LearnablePE(2048, d_model)

        self.enc_layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(e_layers)])
        self.distills    = nn.ModuleList([DistillConv(d_model, dropout) for _ in range(e_layers-1)])

        self.dec_layers = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(d_layers)])
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x):  # x: [B,T,F]
        B,T,F = x.shape
        # ----- Encoder -----
        z = self.enc_in(x)                          # [B,T,d]
        z = self.pos_enc(z)
        for i, enc in enumerate(self.enc_layers):
            z = enc(z)
            if i < len(self.distills):              # 下采样 token 长度
                z = self.distills[i](z)             # [B,T//2,d]...

        mem = z                                     # [B,Le,d]

        # ----- Decoder (label_len 历史 + pred_len 占位零) -----
        Ld = self.label_len + self.pred_len
        assert self.label_len <= T, "label_len 必须 <= 输入序列长度"
        dec_hist = x[:, -self.label_len:, :]        # [B,Llabel,F]
        dec_pred = torch.zeros(B, self.pred_len, F, device=x.device)
        dec_inp  = torch.cat([dec_hist, dec_pred], dim=1)     # [B,Ld,F]
        dec = self.dec_in(dec_inp); dec = self.pos_enc(dec)

        for dec_layer in self.dec_layers:
            dec = dec_layer(dec, mem)

        y = self.head(dec[:, -1, :])                # 取最后一步
        return y

# ----------------- 6) 统一训练/评估 -----------------
def train_model(model, name, X_test_s, y_test_s, ycurr_test, predict_delta=False, sy=None):
    opt = torch.optim.Adam(model.parameters(), lr=BASE_LR, weight_decay=WEIGHT_DECAY)
    crit = nn.HuberLoss(delta=1.0)
    scaler = torch.cuda.amp.GradScaler(enabled=AMP)

    best = float("inf"); bad = 0
    ckpt = os.path.join(CKPT_DIR, f"{name}.pth")

    for epoch in range(1, EPOCHS+1):
        curr_lr = cosine_warmup_lr(opt, BASE_LR, epoch-1, WARMUP_EPOCHS, EPOCHS)

        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=AMP):
                pred = model(xb)        # [B,1] (scaled)
                loss = crit(pred, yb)
            scaler.scale(loss).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()

        # val
        model.eval()
        with torch.no_grad():
            preds, trues = [], []
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                with torch.cuda.amp.autocast(enabled=AMP):
                    pred = model(xb).cpu().numpy()
                preds.append(pred); trues.append(yb.cpu().numpy())
        P = np.vstack(preds); T = np.vstack(trues)
        val_rmse = float(np.sqrt(mean_squared_error(T, P)))
        print(f"[{name}] Epoch {epoch:03d} | LR={curr_lr:.5f} | Val RMSE (scaled): {val_rmse:.4f}")

        if val_rmse < best:
            best = val_rmse; bad = 0; torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"[{name}] Early stopping ✅"); break

    # Test (反标准化 + Δ重构)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    with torch.no_grad():
        X = torch.tensor(X_test_s, dtype=torch.float32).to(device)
        with torch.cuda.amp.autocast(enabled=AMP):
            y_hat_s = model(X).cpu().numpy()

    y_hat = sy.inverse_transform(y_hat_s)
    if predict_delta:
        y_pred = ycurr_test + y_hat
        y_true = ycurr_test + y_test
    else:
        y_pred = y_hat
        y_true = y_test

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(np.mean(np.abs(y_true - y_pred)))
    print(f"[{name}] Test (°C): RMSE={rmse:.3f}, MAE={mae:.3f}")

    plt.figure(figsize=(12,4))
    plt.plot(y_true.flatten(), label="Actual y[t+1]")
    plt.plot(y_pred.flatten(), label="Predicted")
    plt.title(f"{name} | RMSE={rmse:.3f}, MAE={mae:.3f}")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(os.path.join(CKPT_DIR, f"{name}_curve.png"), dpi=300)
    plt.show()

    pd.DataFrame({"y_true_next": y_true.flatten(), "y_hat": y_pred.flatten()}) \
      .to_csv(os.path.join(CKPT_DIR, f"{name}_preds.csv"), index=False)

    return name, rmse, mae

# ----------------- 7) 实例化并训练两个基线 -----------------
input_dim = X_train_s.shape[-1]   # F'（可能=4或5，取决于是否包含 past target）

# PatchTST baseline（non-overlap patch）
patch_len = 6
patch_model = PatchTST_Baseline(
    input_dim=input_dim, seq_len=WINDOW, patch_len=patch_len,
    d_model=256, n_heads=4, n_layers=3, d_ff=512, dropout=0.1, pe_learnable=True
).to(device)

# Informer-lite baseline
label_len = WINDOW // 2
informer_model = InformerLite(
    input_dim=input_dim, d_model=256, n_heads=4, e_layers=2, d_layers=1,
    d_ff=512, dropout=0.1, seq_len=WINDOW, label_len=label_len, pred_len=1,
    use_sinusoidal_pe=True
).to(device)

results = []
results.append(train_model(patch_model,   "PatchTST_baseline", X_test_s, y_test_s, ycurr_test,
                           predict_delta=PREDICT_DELTA, sy=sy))
results.append(train_model(informer_model,"Informer_baseline", X_test_s, y_test_s, ycurr_test,
                           predict_delta=PREDICT_DELTA, sy=sy))

print("\n=== Baselines Summary (°C) ===")
for name, rmse, mae in results:
    print(f"{name:18s} | RMSE={rmse:.3f} | MAE={mae:.3f}")


# === Baselines Summary (°C) ===
# PatchTST_baseline  | RMSE=17.250 | MAE=13.117
# Informer_baseline  | RMSE=60.559 | MAE=50.727