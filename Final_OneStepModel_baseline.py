# -*- coding: utf-8 -*-
"""
Baselines for kiln tail temperature forecasting (t -> t+1 min, delta target)
Models: LSTM, CNN-LSTM, Transformer
Pipeline matches PMTNet exactly: same data processing, same delta target,
same optimizer/scheduler/early-stopping, same metrics (RMSE/MAE in °C).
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
random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ========== Config ==========
DATA_XLSX   = "202107.xlsx"            # <-- 修改为你的路径
TARGET_TAG  = "TE14103.PV"
# 你当前筛选的 4 个特征（与论文一致）：
# EXO_FEATS   = ["TE14304.PV", "2M106_03.PV", "M1420Z_AI2.PV", "PIT14102.PV"]
EXO_FEATS   = ["2M106_03.PV", "M1420Z_AI2.PV", "PIT14102.PV"]
INCLUDE_TARGET_HISTORY = True          # 是否把历史目标也作为一个输入通道
WINDOW      = 60                       # 过去 60 分钟
BATCH_SIZE  = 64
EPOCHS      = 200
LR          = 2e-3                     # 初始学习率（warmup+cosine）
WEIGHT_DECAY= 1e-4
PATIENCE    = 20
WARMUP_EPOCHS = 5
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ========== 1) Load & tidy (与 PMTNet 一致) ==========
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

# 保留所需列
use_cols = EXO_FEATS + [TARGET_TAG]
for c in use_cols:
    if c not in df.columns:
        raise ValueError(f"缺失列: {c}")
df = df[use_cols].dropna()

# ========== 2) Build sequences for delta target ==========
# 输入 X：4 个外生特征 + （可选）历史目标（不包含未来）
if INCLUDE_TARGET_HISTORY:
    X_all = np.concatenate([df[EXO_FEATS].values, df[[TARGET_TAG]].values], axis=1)  # [N, F(+1)]
else:
    X_all = df[EXO_FEATS].values

y_all = df[TARGET_TAG].values.reshape(-1,1).astype(np.float32)

def make_sequences_delta(X, y, window):
    X_seq, delta_seq, y_curr_seq = [], [], []
    # 预测 delta(t+1) = y[t+1] - y[t]，因此循环到 len(X)-1
    for t in range(window, len(X)-1):
        X_seq.append(X[t-window:t])        # [window, F]
        delta_seq.append(y[t+1] - y[t])    # 标量增量
        y_curr_seq.append(y[t])            # 重构 y[t+1] 时需要
    return (np.asarray(X_seq, dtype=np.float32),
            np.asarray(delta_seq, dtype=np.float32),
            np.asarray(y_curr_seq, dtype=np.float32))

X_seq, delta_seq, y_curr_seq = make_sequences_delta(X_all.astype(np.float32), y_all, WINDOW)
N = len(X_seq)
n_train = int(N * 0.70)
n_val   = int(N * 0.15)
n_test  = N - n_train - n_val

X_train, d_train, ycurr_train = X_seq[:n_train],                 delta_seq[:n_train],                 y_curr_seq[:n_train]
X_val,   d_val,   ycurr_val   = X_seq[n_train:n_train+n_val],    delta_seq[n_train:n_train+n_val],    y_curr_seq[n_train:n_train+n_val]
X_test,  d_test,  ycurr_test  = X_seq[n_train+n_val:],           delta_seq[n_train+n_val:],           y_curr_seq[n_train+n_val:]

# ========== 3) Scaling (fit on TRAIN only) ==========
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

sd = StandardScaler()   # for delta target
sy = StandardScaler()   # for y_curr (stability; not used in metrics)
d_train_s = sd.fit_transform(d_train)
d_val_s   = sd.transform(d_val)
d_test_s  = sd.transform(d_test)

ycurr_train_s = sy.fit_transform(ycurr_train)
ycurr_val_s   = sy.transform(ycurr_val)
ycurr_test_s  = sy.transform(ycurr_test)

# DataLoaders: 序列输入 [B, T, F]
def make_loader_seq(X, d, batch=BATCH_SIZE, shuffle=False):
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                       torch.tensor(d, dtype=torch.float32))
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, drop_last=False)

train_loader = make_loader_seq(X_train_s, d_train_s, shuffle=True)
val_loader   = make_loader_seq(X_val_s,   d_val_s,   shuffle=False)

# ========== 4) Scheduler ==========
def cosine_warmup_lr(optimizer, base_lr, epoch, warmup_epochs, total_epochs):
    if epoch < warmup_epochs:
        lr = base_lr * float(epoch + 1) / float(warmup_epochs)
    else:
        t = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        lr = 0.5 * base_lr * (1 + math.cos(math.pi * t))
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr

# ========== 5) Baseline Models ==========
class LSTMRegressor(nn.Module):
    """2-layer LSTM over [T,F] -> last hidden -> FC(1)"""
    def __init__(self, input_dim, hidden=128, num_layers=2, drop=0.1):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, num_layers=num_layers,
                            batch_first=True, dropout=drop)
        self.fc = nn.Linear(hidden, 1)
    def forward(self, x):           # x: [B,T,F]
        out, (h, c) = self.lstm(x)  # h: [num_layers, B, hidden]
        h_last = h[-1]              # [B, hidden]
        return self.fc(h_last)      # [B,1]

class CNNLSTMRegressor(nn.Module):
    """Temporal Conv1d (along T) -> LSTM -> FC"""
    def __init__(self, input_dim, conv_hidden=64, lstm_hidden=128,
                 num_layers=1, drop=0.1, k=5):
        super().__init__()
        # Conv over time: input [B,T,F] -> permute to [B,F,T]
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, conv_hidden, kernel_size=k, padding=k//2),
            nn.ReLU(),
            nn.Conv1d(conv_hidden, conv_hidden, kernel_size=k, padding=k//2, dilation=2),
            nn.ReLU()
        )
        self.lstm = nn.LSTM(conv_hidden, lstm_hidden, num_layers=num_layers,
                            batch_first=True, dropout=drop)
        self.fc = nn.Linear(lstm_hidden, 1)
    def forward(self, x):                # x: [B,T,F]
        x = x.permute(0, 2, 1)           # [B,F,T]
        x = self.conv(x)                 # [B,C,T]
        x = x.permute(0, 2, 1)           # [B,T,C]
        out, (h, c) = self.lstm(x)
        h_last = h[-1]
        return self.fc(h_last)

class PositionalEncoding(nn.Module):
    """Sine-cosine PE"""
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))  # [1,max_len,d]
    def forward(self, x):                  # x: [B,T,d]
        T = x.size(1)
        return x + self.pe[:, :T, :]

class TransformerTSRegressor(nn.Module):
    """Linear embed F->d + PE + TransformerEncoder -> pool(last) -> FC"""
    def __init__(self, input_dim, d_model=128, nhead=4, ff=256, n_layers=2, drop=0.1):
        super().__init__()
        self.in_proj = nn.Linear(input_dim, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                               dim_feedforward=ff, dropout=drop,
                                               batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.pe = PositionalEncoding(d_model)
        self.fc = nn.Linear(d_model, 1)
    def forward(self, x):                 # x: [B,T,F]
        x = self.in_proj(x)               # [B,T,d]
        x = self.pe(x)                    # add sinusoidal PE
        h = self.encoder(x)               # [B,T,d]
        h_last = h[:, -1, :]              # pool last token
        return self.fc(h_last)            # [B,1]

# ========== 6) Unified Train/Eval ==========
def train_eval_baseline(model_name, model_ctor, *, patience=PATIENCE):
    model = model_ctor().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    crit = nn.HuberLoss(delta=1.0)

    best_val = float("inf"); bad = 0
    ckpt = f"ckpt_baseline_{model_name}.pth"

    for epoch in range(1, EPOCHS+1):
        curr_lr = cosine_warmup_lr(opt, LR, epoch-1, WARMUP_EPOCHS, EPOCHS)

        model.train()
        for xb, db in train_loader:
            xb, db = xb.to(device), db.to(device)
            opt.zero_grad()
            d_hat = model(xb)             # predict delta (scaled)
            loss = crit(d_hat, db)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # validation
        model.eval()
        with torch.no_grad():
            vpred, vtrue = [], []
            for xb, db in val_loader:
                xb, db = xb.to(device), db.to(device)
                vpred.append(model(xb).cpu().numpy())
                vtrue.append(db.cpu().numpy())
            vp = np.vstack(vpred); vt = np.vstack(vtrue)
            val_rmse = np.sqrt(mean_squared_error(vt, vp))
        print(f"[{model_name:12s}] Epoch {epoch:03d} | LR={curr_lr:.5f} | Val RMSE (delta, scaled): {val_rmse:.4f}")

        if val_rmse < best_val:
            best_val = val_rmse
            torch.save(model.state_dict(), ckpt)
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"[{model_name}] Early stopping ✅"); break

    # ---- Test: 反标准化增量并重建 y[t+1]（℃） ----
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    with torch.no_grad():
        X_test_t = torch.tensor(X_test_s, dtype=torch.float32).to(device)  # 序列输入
        d_hat_s = model(X_test_t).cpu().numpy()                            # 标准化空间
    d_hat = sd.inverse_transform(d_hat_s)                                  # 反标准化到 ℃ 的增量
    y_hat = ycurr_test + d_hat                                             # y[t] + delta_hat
    y_true_next = ycurr_test + d_test                                      # 真值 y[t+1]

    rmse = np.sqrt(mean_squared_error(y_true_next, y_hat))
    mae  = mean_absolute_error(y_true_next, y_hat)
    print(f"[{model_name}] Test (°C): RMSE={rmse:.2f}, MAE={mae:.2f}\n")
    return model_name, rmse, mae

# ========== 7) Run all baselines ==========
INPUT_DIM = X_train_s.shape[-1]  # F (+past target if enabled)

def LSTM_ctor():
    return LSTMRegressor(input_dim=INPUT_DIM, hidden=128, num_layers=2, drop=0.1)

def CNNLSTM_ctor():
    return CNNLSTMRegressor(input_dim=INPUT_DIM, conv_hidden=64,
                            lstm_hidden=128, num_layers=1, drop=0.1, k=5)

def Transformer_ctor():
    return TransformerTSRegressor(input_dim=INPUT_DIM, d_model=128,
                                  nhead=4, ff=256, n_layers=2, drop=0.1)

results = []
for name, ctor in [
    ("LSTM", LSTM_ctor),
    ("CNN-LSTM", CNNLSTM_ctor),
    ("Transformer", Transformer_ctor),
]:
    results.append(train_eval_baseline(name, ctor))

print("=== Baseline Summary (°C) ===")
for name, rmse, mae in results:
    print(f"{name:12s} | RMSE={rmse:.2f} | MAE={mae:.2f}")


# EXO_FEATS   = ["2M106_03.PV", "M1420Z_AI2.PV", "PIT14102.PV"]
# [LSTM] Test (°C): RMSE=0.46, MAE=0.27
# === Baseline Summary (°C) ===
# LSTM         | RMSE=0.46 | MAE=0.27
# CNN-LSTM     | RMSE=0.60 | MAE=0.42
# Transformer  | RMSE=0.55 | MAE=0.38