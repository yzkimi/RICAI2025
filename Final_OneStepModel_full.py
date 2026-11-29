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
torch.backends.cudnn.benchmark = False

# ========== Config ==========
DATA_XLSX   = "202107.xlsx"         # TODO: 修改为你的路径
TARGET_TAG  = "TE14103.PV"
# EXO_FEATS   = ["TE14304.PV", "2M106_03.PV", "M1420Z_AI2.PV", "PIT14102.PV"]
EXO_FEATS   = ["2M106_03.PV", "M1420Z_AI2.PV", "PIT14102.PV"]
INCLUDE_TARGET_HISTORY = True       # 把历史目标加入输入
WINDOW      = 60                    # 过去 60 分钟
PATCH_SIZE  = 6                     # 每个 patch 长度
BATCH_SIZE  = 64
EPOCHS      = 200
LR          = 2e-3                  # 初始学习率（配合warmup+cosine）
WEIGHT_DECAY= 1e-4
PATIENCE    = 20
WARMUP_EPOCHS = 5
CKPT_PATH   = "best_patchmicn_delta.pth"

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

# ========== 2) Build inputs (X with past target) & delta target ==========
# 输入X：四个外生特征 + （可选）历史目标（不包含未来）
if INCLUDE_TARGET_HISTORY:
    X_all = np.concatenate([df[EXO_FEATS].values, df[[TARGET_TAG]].values], axis=1)  # shape: [N, 5]
    feat_names = EXO_FEATS + [TARGET_TAG + "_hist"]
else:
    X_all = df[EXO_FEATS].values
    feat_names = EXO_FEATS

y_all = df[TARGET_TAG].values.reshape(-1,1).astype(np.float32)

# 构造窗口，目标为 “下一步增量”：delta_y[t] = y[t] - y[t-1]，我们要预测 y[t+1]-y[t]
def make_sequences_delta(X, y, window):
    X_seq, delta_seq, y_curr_seq = [], [], []
    # 注意索引：窗口覆盖到 t，预测 delta(t+1) = y[t+1] - y[t]
    for t in range(window, len(X)-1):     # 需要 t+1
        X_seq.append(X[t-window:t])       # [window, F]
        delta_seq.append(y[t+1] - y[t])   # 标量增量
        y_curr_seq.append(y[t])           # 当前 y[t]，用于复原 y_hat[t+1]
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
sy = StandardScaler()  # y_curr 的尺度（用于可选分析，不直接评估）
d_train_s = sd.fit_transform(d_train)             # 目标是“增量”的标准化
d_val_s   = sd.transform(d_val)
d_test_s  = sd.transform(d_test)

ycurr_train_s = sy.fit_transform(ycurr_train)     # 非必须，只是保持数值稳定
ycurr_val_s   = sy.transform(ycurr_val)
ycurr_test_s  = sy.transform(ycurr_test)

# ========== 4) Patchify ==========
assert WINDOW % PATCH_SIZE == 0, "WINDOW 必须能被 PATCH_SIZE 整除"
NUM_PATCH = WINDOW // PATCH_SIZE

def to_patches(X):
    # [B, T, F] -> [B, P, L, F]
    B,T,F = X.shape
    return X.reshape(B, NUM_PATCH, PATCH_SIZE, F)

X_train_p = to_patches(X_train_s)
X_val_p   = to_patches(X_val_s)
X_test_p  = to_patches(X_test_s)

# DataLoaders
def make_loader(X, d, batch=BATCH_SIZE, shuffle=False):
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                       torch.tensor(d, dtype=torch.float32))
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, drop_last=False)

train_loader = make_loader(X_train_p, d_train_s, shuffle=True)
val_loader   = make_loader(X_val_p,   d_val_s,   shuffle=False)

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

# =========================================================
# 1) 可开关模块的 PMTNet 消融模型
#    - use_micn:     是否启用 MICN 多尺度卷积
#    - use_trans:    是否启用 Transformer 编码器
#    - use_pe:       是否加入可学习位置编码
#    - use_patch_proj: 是否使用“补丁式嵌入”（Flatten(L*F)->Linear->d）
#                      若 False：对每个 patch 先在时间维 L 做均值，再做特征线性投影 F->d
#    - pool:         'last' 或 'mean' 进行 token 聚合
# =========================================================
class PMTNetAblation(nn.Module):
    def __init__(self, patch_len, input_dim, num_patches,
                 d_model=128, nhead=4, ff=256, n_layers=2, p_drop=0.1,
                 use_micn=True, use_trans=True, use_pe=True, use_patch_proj=True,
                 pool='last'):
        super().__init__()
        self.patch_len = patch_len
        self.input_dim = input_dim
        self.num_patches = num_patches
        self.use_micn = use_micn
        self.use_trans = use_trans
        self.use_pe = use_pe
        self.use_patch_proj = use_patch_proj
        self.pool = pool

        # (A) 补丁式嵌入
        if self.use_patch_proj:
            # Patch Flatten(L*F)->Linear(d)
            self.proj = nn.Linear(patch_len * input_dim, d_model)
        else:
            # 去掉 patch embedding：对 L 做均值，再做 F->d 的线性投影
            self.feat_proj = nn.Linear(input_dim, d_model)

        # (B) 可学习位置编码（按 patch token）
        if self.use_pe:
            self.pe = nn.Parameter(torch.randn(1, num_patches, d_model))
        else:
            self.register_parameter('pe', None)

        self.dropout = nn.Dropout(p_drop)

        # (C) MICN：沿 patch 维做卷积（多尺度）
        if self.use_micn:
            self.micn = nn.Sequential(
                nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, dilation=2),
                nn.ReLU()
            )
        else:
            self.micn = nn.Identity()

        # (D) Transformer 编码器
        if self.use_trans:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=ff,
                dropout=p_drop, batch_first=False
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        else:
            self.encoder = nn.Identity()

        # (E) 回归头
        self.fc = nn.Linear(d_model, 1)

    def forward(self, x):
        """
        x: [B, P, L, F] (P=num_patches, L=patch_len, F=input_dim)
        输出: delta_hat (标准化空间)
        """
        B, P, L, F = x.shape

        if self.use_patch_proj:
            # 原始 PMTNet 的 Patch Embedding：Flatten(L*F) -> Linear(d)
            x = x.view(B, P, L * F)        # [B, P, L*F]
            x = self.proj(x)               # [B, P, d]
        else:
            # w/o Patch Embedding：先在 L 上均值 -> [B,P,F]，再做 F->d 投影
            x = x.mean(dim=2)              # [B, P, F]
            x = self.feat_proj(x)          # [B, P, d]

        if self.use_pe:
            x = x + self.pe[:, :P, :]      # 位置编码

        x = self.dropout(x)                 # [B,P,d]

        # MICN: [B,P,d] -> [B,d,P] -> 卷积 -> [B,d,P]
        x = x.permute(0, 2, 1)
        x = self.micn(x)

        # Transformer: [P,B,d]
        x = x.permute(2, 0, 1)
        x = self.encoder(x)

        # Pooling
        if self.pool == 'mean':
            h = x.mean(dim=0)              # [B,d]
        else:
            h = x[-1]                      # [B,d] 取最后 token

        return self.fc(h)                  # [B,1]
    

# =========================================================
# 2) 变体构建器：按名称返回对应开关组合
#    你可以在训练前调用 build_pmt_variant("full"/"no-micn"/"no-pe"/"no-patch")
# =========================================================
def build_pmt_variant(name, *, patch_len, input_dim, num_patches,
                      d_model=128, nhead=4, ff=256, n_layers=2, p_drop=0.1,
                      pool='last'):
    name = name.lower()
    if name in ["full", "pmtnet", "pmt-full"]:
        cfg = dict(use_micn=True,  use_trans=True,  use_pe=True,  use_patch_proj=True)
    elif name in ["no-micn", "w/o-micn"]:
        cfg = dict(use_micn=False, use_trans=True,  use_pe=True,  use_patch_proj=True)
    elif name in ["no-pe", "w/o-pe"]:
        cfg = dict(use_micn=True,  use_trans=True,  use_pe=False, use_patch_proj=True)
    elif name in ["no-patch", "w/o-patch"]:
        cfg = dict(use_micn=True,  use_trans=True,  use_pe=True,  use_patch_proj=False)
    else:
        raise ValueError(f"Unknown variant: {name}")

    return PMTNetAblation(
        patch_len=patch_len, input_dim=input_dim, num_patches=num_patches,
        d_model=d_model, nhead=nhead, ff=ff, n_layers=n_layers, p_drop=p_drop,
        pool=pool, **cfg
    )

# Warmup + Cosine 调度
def cosine_warmup_lr(optimizer, base_lr, epoch, warmup_epochs, total_epochs):
    if epoch < warmup_epochs:
        lr = base_lr * float(epoch + 1) / float(warmup_epochs)
    else:
        # Cosine from base_lr -> ~0
        t = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        lr = 0.5 * base_lr * (1 + math.cos(math.pi * t))
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr

# =========================================================
# 3) 一键训练与测试单个变体（复用你脚本中的全局变量）
#    需要：cosine_warmup_lr(), train_loader, val_loader,
#          X_test_p, sd, ycurr_test, d_test, device, EPOCHS, LR, ...
# =========================================================
def train_eval_variant(variant_name, *, ckpt_dir=".", patience=20):
    model = build_pmt_variant(
        name=variant_name,
        patch_len=PATCH_SIZE,
        input_dim=X_train_p.shape[-1],
        num_patches=NUM_PATCH,
        d_model=128, nhead=4, ff=256, n_layers=2, p_drop=0.1,
        pool='last'
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    crit = nn.HuberLoss(delta=1.0)
    best_val = float("inf"); bad = 0
    ckpt = f"{ckpt_dir}/ckpt_{variant_name}.pth"

    for epoch in range(1, EPOCHS+1):
        curr_lr = cosine_warmup_lr(opt, LR, epoch-1, WARMUP_EPOCHS, EPOCHS)

        model.train()
        for xb, db in train_loader:
            xb, db = xb.to(device), db.to(device)
            opt.zero_grad()
            d_hat = model(xb)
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

        print(f"[{variant_name:9s}] Epoch {epoch:03d} | LR={curr_lr:.5f} | Val RMSE (delta, scaled): {val_rmse:.4f}")

        if val_rmse < best_val:
            best_val = val_rmse
            torch.save(model.state_dict(), ckpt)
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"[{variant_name}] Early stopping ✅"); break

    # ---- Test: 复原摄氏度 ----
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    with torch.no_grad():
        X_test_t = torch.tensor(X_test_p, dtype=torch.float32).to(device)
        d_hat_s = model(X_test_t).cpu().numpy()
    d_hat = sd.inverse_transform(d_hat_s)
    y_hat = ycurr_test + d_hat
    y_true_next = ycurr_test + d_test

    rmse = np.sqrt(mean_squared_error(y_true_next, y_hat))
    mae  = mean_absolute_error(y_true_next, y_hat)
    print(f"[{variant_name}] Test (°C): RMSE={rmse:.2f}, MAE={mae:.2f}\n")
    return variant_name, rmse, mae

# variants = ["full", "no-micn", "no-pe", "no-patch"]  # 需要哪几个就写哪几个
# results = [train_eval_variant(v, ckpt_dir=".") for v in variants]

# print("=== Ablation Summary (°C) ===")
# for name, rmse, mae in results:
#     print(f"{name:9s} | RMSE={rmse:.2f} | MAE={mae:.2f}")

# === Run ONE variant ===
variant = "full"   # 可改成: "no-micn" / "no-pe" / "no-patch"
name, rmse, mae = train_eval_variant(variant, ckpt_dir=".")
print("=== Ablation (°C) ===")
print(f"{name:9s} | RMSE={rmse:.2f} | MAE={mae:.2f}")


# 两种结果
# EXO_FEATS   = ["TE14304.PV", "2M106_03.PV", "M1420Z_AI2.PV", "PIT14102.PV"]
# full      | RMSE=0.43 | MAE=0.25

# EXO_FEATS   = ["2M106_03.PV", "M1420Z_AI2.PV", "PIT14102.PV"]
# [Test] (Celsius) RMSE=0.40, MAE=0.24