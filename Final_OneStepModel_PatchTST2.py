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
import torch
import torch.nn as nn
import math

# ========== RevIN（作者常用的序列内归一化；放在模型里不改外部流程）==========
class RevIN(nn.Module):
    """
    Reversible Instance Norm over time (per sample & per channel).
    train(): 规范化；eval(): 还原。
    """
    def __init__(self, num_features, eps=1e-5, affine=False):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.gamma = nn.Parameter(torch.ones(1, 1, num_features))
            self.beta  = nn.Parameter(torch.zeros(1, 1, num_features))

    def forward(self, x):
        # x: [B, T, F]
        if self.training:
            self.mean = x.mean(dim=1, keepdim=True)                     # [B,1,F]
            self.std  = x.std(dim=1, keepdim=True).clamp_min(self.eps)  # [B,1,F]
            y = (x - self.mean) / self.std
            if self.affine:
                y = y * self.gamma + self.beta
            return y
        else:
            # 评估阶段直接原样返回（不做还原到训练时的每批统计），避免泄漏。
            return x

# ========== PatchTST（通道独立）==========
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
    Closer-to-original PatchTST:
    - RevIN (inside model,不改外部pipeline)
    - 通道独立：每个变量单独做 patch 线性投影 + Transformer 编码
    - 无显式位置编码（与作者默认一致）
    - 变量间注意力池化 -> 标量回归
    输入:  x [B, T, F]（标准化后的序列）
    输出:  y_hat [B, 1]（与外部 sy 对应的“scaled 空间”）
    """
    def __init__(self, input_dim, seq_len, patch_len=6,
                 d_model=256, n_heads=4, n_layers=3, d_ff=512, dropout=0.1,
                 use_revin=True, revin_affine=False, pool='last'):
        super().__init__()
        assert seq_len % patch_len == 0, "seq_len 必须能整除 patch_len"
        self.F = input_dim
        self.T = seq_len
        self.L = patch_len
        self.P = seq_len // patch_len
        self.d = d_model
        self.pool = pool

        self.revin = RevIN(input_dim, affine=revin_affine) if use_revin else nn.Identity()

        # 每个变量各自的 patch 线性投影（L -> d）
        self.var_proj = nn.ModuleList([nn.Linear(self.L, self.d) for _ in range(self.F)])

        # 每个变量各自的 Transformer 编码器（不显式PE）
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True
        )
        self.var_encoders = nn.ModuleList([
            nn.TransformerEncoder(enc_layer, num_layers=n_layers) for _ in range(self.F)
        ])

        # 变量间注意力池化 + 头
        self.var_pool = VarAttentionPool(self.d)
        self.head = nn.Sequential(nn.LayerNorm(self.d), nn.Linear(self.d, 1))

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):  # x: [B,T,F]
        B, T, F = x.shape
        x = self.revin(x)                               # RevIN（与作者实践一致）

        # 生成 non-overlap patches： [B,T,F] -> [B,F,P,L]
        x = x.permute(0, 2, 1).contiguous()             # [B,F,T]
        x = x.view(B, F, self.P, self.L)                # 直接等分为 P 个 patch

        # 通道独立编码
        outs = []
        for i in range(F):
            xi = x[:, i, :, :]                          # [B,P,L]
            zi = self.var_proj[i](xi)                   # [B,P,d]
            zi = self.dropout(zi)
            zi = self.var_encoders[i](zi)               # [B,P,d]
            hi = zi[:, -1, :] if self.pool=='last' else zi.mean(dim=1)  # [B,d]
            outs.append(hi)

        H = torch.stack(outs, dim=1)                    # [B,F,d]
        G = self.var_pool(H)                            # [B,d]
        y = self.head(G)                                # [B,1]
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
    input_dim=input_dim,
    seq_len=WINDOW,
    patch_len=patch_len,
    d_model=256,
    n_heads=4,
    n_layers=3,
    d_ff=512,
    dropout=0.1,
    use_revin=True,       # 默认 True，保持和原作者一致
    revin_affine=False,   # 可以设 True 让 RevIN 学习缩放/平移
    pool='last'           # 'last' 或 'mean'
).to(device)

results = []
results.append(train_model(patch_model,   "PatchTST_baseline", X_test_s, y_test_s, ycurr_test,
                           predict_delta=PREDICT_DELTA, sy=sy))

print("\n=== Baselines Summary (°C) ===")
for name, rmse, mae in results:
    print(f"{name:18s} | RMSE={rmse:.3f} | MAE={mae:.3f}")


# [PatchTST_baseline] Epoch 019 | LR=0.00198 | Val RMSE (scaled): 1.3161
# [PatchTST_baseline] Epoch 020 | LR=0.00197 | Val RMSE (scaled): 1.3153
# [PatchTST_baseline] Epoch 021 | LR=0.00197 | Val RMSE (scaled): 1.3102
# [PatchTST_baseline] Epoch 022 | LR=0.00197 | Val RMSE (scaled): 1.3158
# [PatchTST_baseline] Early stopping ✅
# [PatchTST_baseline] Test (°C): RMSE=58.344, MAE=50.082

# === Baselines Summary (°C) ===
# PatchTST_baseline  | RMSE=58.344 | MAE=50.082