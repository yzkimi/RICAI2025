# -*- coding: utf-8 -*-
"""
GRU Baseline for Kiln Tail Temperature (t -> t+1 min) with delta-target:
- Inputs: 4 screened exogenous features + past target TE14103.PV (endogenous)
- Target: Delta y = y[t+1] - y[t], then reconstruct y_hat[t+1] = y[t] + delta_hat
- Model: GRU (sequence-to-one on standardized delta target)
"""

import os, random, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ========== Reproducibility ==========
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = True   # 更快

# ========== Config ==========
DATA_XLSX   = "202107.xlsx"         # TODO: 改成你的实际路径
TARGET_TAG  = "TE14103.PV"
# 使用你最终筛选的 4 个特征（示例：TE14304.PV、2M106_03.PV、M1420Z_AI2.PV、PIT14102.PV）
EXO_FEATS   = ["2M106_03.PV", "M1420Z_AI2.PV", "PIT14102.PV"]
INCLUDE_TARGET_HISTORY = True       # 把历史目标加入输入（内生）
WINDOW      = 60                    # 过去 60 分钟
BATCH_SIZE  = 64
EPOCHS      = 200
BASE_LR     = 2e-3                  # 初始学习率（配合 warmup+cosine）
WEIGHT_DECAY= 1e-4
PATIENCE    = 20
WARMUP_EPOCHS = 5
CKPT_PATH   = "ckpt_gru_delta.pth"
AMP         = True                  # A100 上建议开启混合精度以提速

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ========== 1) Load & tidy ==========
df_raw = pd.read_excel(DATA_XLSX)

def promote_header_if_needed(df):
    row0 = df.iloc[0].astype(str).str.upper().tolist()
    if any(tok in " ".join(row0) for tok in ["PV","TE","PT","PIT","AIA","M","TIME","时间"]):
        new_df = df.iloc[1:].copy()
        new_df.columns = df.iloc[0]
        new_df.reset_index(drop=True, inplace=True)
        return new_df
    return df.copy()

df = promote_header_if_needed(df_raw)

# 时间列识别
time_col = None
for c in df.columns:
    if c in ["时间","Time","time","timestamp","Timestamp","Datetime","datetime"]:
        time_col = c; break
if time_col is None:
    raise ValueError("未找到时间列（例如 时间/Time/timestamp）")

df = df.rename(columns={time_col: "时间"})
df["时间"] = pd.to_datetime(df["时间"], errors="coerce")
df = df.dropna(subset=["时间"]).sort_values("时间").set_index("时间")

# 数值化
for c in df.columns:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# 仅保留所需列
use_cols = EXO_FEATS + [TARGET_TAG]
for c in use_cols:
    if c not in df.columns:
        raise ValueError(f"缺失列: {c}")
df = df[use_cols].dropna()

# ========== 2) Build inputs & delta target ==========
# 输入X：四个外生特征 + （可选）历史目标（不包含未来）
if INCLUDE_TARGET_HISTORY:
    X_all = np.concatenate([df[EXO_FEATS].values, df[[TARGET_TAG]].values], axis=1)  # [N, F(=4/5)]
    feat_names = EXO_FEATS + [TARGET_TAG + "_hist"]
else:
    X_all = df[EXO_FEATS].values
    feat_names = EXO_FEATS

y_all = df[TARGET_TAG].values.reshape(-1,1).astype(np.float32)

# 构造窗口，目标为 “下一步增量”：delta_y[t+1] = y[t+1] - y[t]
def make_sequences_delta(X, y, window):
    X_seq, delta_seq, y_curr_seq = [], [], []
    for t in range(window, len(X)-1):     # 需要 t+1
        X_seq.append(X[t-window:t])       # [window, F]
        delta_seq.append(y[t+1] - y[t])   # 标量增量
        y_curr_seq.append(y[t])           # 当前 y[t]，用于复原 y_hat[t+1]
    return (np.asarray(X_seq, dtype=np.float32),
            np.asarray(delta_seq, dtype=np.float32),
            np.asarray(y_curr_seq, dtype=np.float32))

X_seq, delta_seq, y_curr_seq = make_sequences_delta(X_all.astype(np.float32), y_all, WINDOW)
N = len(X_seq)
n_train = int(N * 0.70)   # 时间顺序划分
n_val   = int(N * 0.15)
n_test  = N - n_train - n_val

X_train, d_train, ycurr_train = X_seq[:n_train],                 delta_seq[:n_train],                 y_curr_seq[:n_train]
X_val,   d_val,   ycurr_val   = X_seq[n_train:n_train+n_val],    delta_seq[n_train:n_train+n_val],    y_curr_seq[n_train:n_train+n_val]
X_test,  d_test,  ycurr_test  = X_seq[n_train+n_val:],           delta_seq[n_train+n_val:],           y_curr_seq[n_train+n_val:]

# ========== 3) Scaling (fit on TRAIN only) ==========
# 对 X：按特征标准化（展平时间维再拟合）
sx = StandardScaler()
Xtr_2d = X_train.reshape(-1, X_train.shape[-1])
sx.fit(Xtr_2d)

def transform_X(X):
    shp = X.shape
    X2 = X.reshape(-1, shp[-1])
    X2 = sx.transform(X2)
    return X2.reshape(shp)

X_train_s = transform_X(X_train)
X_val_s   = transform_X(X_val)
X_test_s  = transform_X(X_test)

# 对 delta_y 和 y_curr 分别标准化（仅训练集拟合）
sd = StandardScaler()
sy = StandardScaler()
d_train_s = sd.fit_transform(d_train)             # 目标是“增量”的标准化
d_val_s   = sd.transform(d_val)
d_test_s  = sd.transform(d_test)

ycurr_train_s = sy.fit_transform(ycurr_train)     # 非必须，只为数值一致性
ycurr_val_s   = sy.transform(ycurr_val)
ycurr_test_s  = sy.transform(ycurr_test)

# ========== 4) DataLoaders (no patching for GRU) ==========
def make_loader(X, d, batch=BATCH_SIZE, shuffle=False):
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                       torch.tensor(d, dtype=torch.float32))
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, drop_last=False)

train_loader = make_loader(X_train_s, d_train_s, shuffle=True)
val_loader   = make_loader(X_val_s,   d_val_s,   shuffle=False)

# ========== 5) GRU Model ==========
class GRUModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_layers=2, dropout=0.1, output_dim=1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # x: [B, T, F]
        out, _ = self.gru(x)      # [B, T, H]
        out = self.dropout(out[:, -1, :])  # 取最后时间步
        out = self.fc(out)         # [B, 1]  -> 标准化空间的 delta_hat
        return out

model = GRUModel(input_dim=X_train_s.shape[-1], hidden_dim=128, num_layers=2, dropout=0.1).to(device)

opt = torch.optim.Adam(model.parameters(), lr=BASE_LR, weight_decay=WEIGHT_DECAY)
crit = nn.HuberLoss(delta=1.0)  # 更稳健
scaler = torch.cuda.amp.GradScaler(enabled=AMP)

# Warmup + Cosine 调度
def cosine_warmup_lr(optimizer, base_lr, epoch, warmup_epochs, total_epochs):
    if epoch < warmup_epochs:
        lr = base_lr * float(epoch + 1) / float(warmup_epochs)
    else:
        t = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        lr = 0.5 * base_lr * (1 + math.cos(math.pi * t))
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr

# ========== 6) Train + early stopping ==========
best_val = float("inf"); bad = 0

for epoch in range(1, EPOCHS+1):
    curr_lr = cosine_warmup_lr(opt, BASE_LR, epoch-1, WARMUP_EPOCHS, EPOCHS)

    model.train()
    for xb, db in train_loader:
        xb, db = xb.to(device), db.to(device)
        opt.zero_grad()
        with torch.cuda.amp.autocast(enabled=AMP):
            d_hat = model(xb)                  # 预测增量（标准化空间）
            loss = crit(d_hat, db)
        scaler.scale(loss).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    # validate
    model.eval()
    with torch.no_grad():
        vpred, vtrue = [], []
        for xb, db in val_loader:
            xb, db = xb.to(device), db.to(device)
            with torch.cuda.amp.autocast(enabled=AMP):
                vpred.append(model(xb).cpu().numpy())
            vtrue.append(db.cpu().numpy())
        vp = np.vstack(vpred); vt = np.vstack(vtrue)
        val_rmse = np.sqrt(mean_squared_error(vt, vp))
    print(f"[GRU] Epoch {epoch:03d} | LR={curr_lr:.5f} | Val RMSE (delta, scaled): {val_rmse:.4f}")

    if val_rmse < best_val:
        best_val = val_rmse
        torch.save(model.state_dict(), CKPT_PATH)
        bad = 0
    else:
        bad += 1
        if bad >= PATIENCE:
            print("[GRU] Early stopping ✅"); break

# ========== 7) Test: reconstruct y_hat[t+1] in Celsius ==========
model.load_state_dict(torch.load(CKPT_PATH, map_location=device))
model.eval()
with torch.no_grad():
    X_test_t = torch.tensor(X_test_s, dtype=torch.float32).to(device)
    with torch.cuda.amp.autocast(enabled=AMP):
        d_hat_s = model(X_test_t).cpu().numpy()

# 反标准化到原单位的增量
d_hat = sd.inverse_transform(d_hat_s)              # [N_test, 1]
# 复原 y_hat[t+1] = y[t] + delta_hat
y_hat = ycurr_test + d_hat                         # 两者都是原单位（℃）
y_true_next = (ycurr_test + d_test)                # 真值：y[t] + (y[t+1]-y[t]) = y[t+1]

rmse = np.sqrt(mean_squared_error(y_true_next, y_hat))
mae  = mean_absolute_error(y_true_next, y_hat)
print(f"[GRU] Test (°C) RMSE={rmse:.2f}, MAE={mae:.2f}")

# 样本对比（前10个）
print("\nFirst 10 predictions (True vs Pred):")
for i in range(min(10, len(y_hat))):
    print(f"{i:02d} | True={float(y_true_next[i]):.2f}, Pred={float(y_hat[i]):.2f}, "
          f"DeltaTrue={float(d_test[i]):.2f}, DeltaPred={float(d_hat[i]):.2f}")

# ========== 8) Plot & save ==========
plt.figure(figsize=(12,4))
plt.plot(y_true_next, label="Actual y[t+1]")
plt.plot(y_hat, label="Predicted y[t+1]")
plt.title(f"GRU baseline (4 exo + past target, delta target)\nRMSE={rmse:.2f}, MAE={mae:.2f}")
plt.legend(); plt.grid(True); plt.tight_layout()
plt.savefig("gru_delta_test_curve.png", dpi=300)
plt.show()

pd.DataFrame({
    "y_true_next": y_true_next.flatten(),
    "y_hat": y_hat.flatten(),
    "delta_true": d_test.flatten(),
    "delta_hat": d_hat.flatten()
}).to_csv("gru_delta_test_preds.csv", index=False)
print("Saved: checkpoint, curve PNG, and preds CSV.")

# EXO_FEATS   = ["2M106_03.PV", "M1420Z_AI2.PV", "PIT14102.PV"]
# [GRU] Test (°C) RMSE=0.92, MAE=0.55
