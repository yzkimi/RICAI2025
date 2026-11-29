"""
Autoformer (Encoder-Decoder, multi-head auto-correlation, progressive decomposition)
Baseline adapted to your pipeline:
- Input: patched windows [B, P, L, F] -> unpatch to [B, T, F], T = P*L = WINDOW
- Target: multi-step delta \u0394y (t+1..t+PRED_LEN)
- Training: Huber loss on scaled deltas
- Evaluation: inverse-transform to Celsius and compute per-step metrics

NOTE: This is a faithful-but-lightweight re-implementation for quick baseline runs.
It keeps your preprocessing (standardization, sliding windows, patchification) and
uses an encoder-decoder with cross auto-correlation and progressive decomposition.
"""
import os, math, random
from typing import Tuple

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

# =========================
# 0) Reproducibility & Config
# =========================
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ---- User Config ----
DATA_XLSX   = "202107.xlsx"      # <-- Path to data
TARGET_TAG  = "TE14103.PV"
EXO_FEATS   = ["2M106_03.PV", "M1420Z_AI2.PV", "PIT14102.PV"]
INCLUDE_TARGET_HISTORY = True
WINDOW      = 60                  # minutes, also T
PATCH_SIZE  = 6                   # each patch length L
PRED_LEN    = 6                   # multi-step horizon (minutes)
BATCH_SIZE  = 64
EPOCHS      = 200
LR          = 2e-3                # with warmup+cosine
WEIGHT_DECAY= 1e-4
PATIENCE    = 20
WARMUP_EPOCHS = 5
CKPT_DIR    = "."

# Autoformer hyperparams
D_MODEL     = 128
N_HEADS     = 4
DIM_FF      = 256
P_DROP      = 0.1
TOP_K       = 8
DECOMP_KERNEL = 25               # odd number recommended
POOL        = 'last'              # not used by full model (kept for API symmetry)

# =========================
# 1) Data Loading & Preprocessing (same spirit as your pipeline)
# =========================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ---- load ----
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

# ---- time col ----
time_col = None
for c in df.columns:
    if c in ["时间","Time","time","timestamp","Timestamp","Datetime","datetime"]:
        time_col = c; break
if time_col is None:
    raise ValueError("未找到时间列（例如 时间/Time/timestamp）")

df = df.rename(columns={time_col: "时间"})
df["时间"] = pd.to_datetime(df["时间"], errors="coerce")
df = df.dropna(subset=["时间"]).sort_values("时间").set_index("时间")

# numeric cast + clean cols
for c in df.columns:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df.columns = df.columns.astype(str).str.strip()
EXO_FEATS = [c.strip() for c in EXO_FEATS if isinstance(c, str) and c.strip()]

# ---- choose columns ----
use_cols = EXO_FEATS + [TARGET_TAG]
missing = [c for c in use_cols if c not in df.columns]
if missing:
    raise ValueError(f"以下列未在数据中找到: {missing}\n当前列集合样例: {list(df.columns)[:10]} ...")

df = df[use_cols].dropna()

# ---- build sequences (multi-step delta) ----

def make_sequences_delta_multi(X: np.ndarray, y: np.ndarray, window: int, pred_len: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    X: [N,F], y: [N,1]
    returns:
      X_seq: [M, window, F]
      d_seq: [M, pred_len, 1]   (deltas for t+1..t+pred_len)
      y_curr: [M, 1]            (y[t])
    """
    X_seq, d_seq, y_curr = [], [], []
    N = len(X)
    for t in range(window, N - pred_len):
        X_seq.append(X[t-window:t])
        # deltas: [y[t+1]-y[t], y[t+2]-y[t+1], ...]
        deltas = y[t+1:t+pred_len+1] - y[t:t+pred_len]
        d_seq.append(deltas)
        y_curr.append(y[t])
    return (np.asarray(X_seq, dtype=np.float32),
            np.asarray(d_seq, dtype=np.float32),
            np.asarray(y_curr, dtype=np.float32))

# form X_all
if INCLUDE_TARGET_HISTORY:
    X_all = np.concatenate([df[EXO_FEATS].values, df[[TARGET_TAG]].values], axis=1)
    feat_names = EXO_FEATS + [TARGET_TAG + "_hist"]
else:
    X_all = df[EXO_FEATS].values
    feat_names = EXO_FEATS

y_all = df[TARGET_TAG].values.reshape(-1,1).astype(np.float32)

X_seq, d_seq, y_curr_seq = make_sequences_delta_multi(X_all.astype(np.float32), y_all, WINDOW, PRED_LEN)

N = len(X_seq)
n_train = int(N * 0.70)
n_val   = int(N * 0.15)
# n_test inferred

X_train, d_train, ycurr_train = X_seq[:n_train],                 d_seq[:n_train],                 y_curr_seq[:n_train]
X_val,   d_val,   ycurr_val   = X_seq[n_train:n_train+n_val],    d_seq[n_train:n_train+n_val],    y_curr_seq[n_train:n_train+n_val]
X_test,  d_test,  ycurr_test  = X_seq[n_train+n_val:],           d_seq[n_train+n_val:],           y_curr_seq[n_train+n_val:]

# ---- scaling ----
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

# scale deltas per step (flatten)
sd = StandardScaler()
d_train_flat = d_train.reshape(-1, 1)
sd.fit(d_train_flat)

def transform_d(d):
    shp = d.shape
    d2 = d.reshape(-1, 1)
    d2 = sd.transform(d2)
    return d2.reshape(shp)

d_train_s = transform_d(d_train)
d_val_s   = transform_d(d_val)
d_test_s  = transform_d(d_test)

# y_curr scaler is not strictly needed; keep raw for reconstruction

# ---- patchify ----
assert WINDOW % PATCH_SIZE == 0, "WINDOW 必须能被 PATCH_SIZE 整除"
NUM_PATCH = WINDOW // PATCH_SIZE

def to_patches(X):
    B,T,F = X.shape
    P = NUM_PATCH; L = PATCH_SIZE
    assert T == P*L
    return X.reshape(B, P, L, F)

X_train_p = to_patches(X_train_s)
X_val_p   = to_patches(X_val_s)
X_test_p  = to_patches(X_test_s)

# ---- DataLoaders ----
train_loader = DataLoader(TensorDataset(torch.tensor(X_train_p, dtype=torch.float32),
                                        torch.tensor(d_train_s, dtype=torch.float32)),
                          batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
val_loader   = DataLoader(TensorDataset(torch.tensor(X_val_p, dtype=torch.float32),
                                        torch.tensor(d_val_s, dtype=torch.float32)),
                          batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

# =========================
# 2) Autoformer Full (Encoder-Decoder)
# =========================

class MovingAverage(nn.Module):
    """Depthwise 1D moving average, frozen weights = 1/k"""
    def __init__(self, d_model:int, kernel_size:int):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv1d(d_model, d_model, kernel_size,
                              padding=pad, groups=d_model, bias=False)
        with torch.no_grad():
            self.conv.weight.data.zero_()
            self.conv.weight.data[:, 0, :] = 1.0 / kernel_size
        for p in self.conv.parameters():
            p.requires_grad = False
    def forward(self, x):  # x [B,T,D]
        return self.conv(x.transpose(1,2)).transpose(1,2)

class SeriesDecomp(nn.Module):
    def __init__(self, d_model:int, kernel_size:int=25):
        super().__init__()
        self.mavg = MovingAverage(d_model, kernel_size)
    def forward(self, x):
        trend = self.mavg(x)
        seasonal = x - trend
        return seasonal, trend

class AutoCorrelationMHSA(nn.Module):
    """
    Multi-head auto-/cross-correlation (FFT-based) with time-delay aggregation.
    If memory is None -> self-correlation; otherwise cross-correlation vs memory.
    """
    def __init__(self, d_model:int, n_heads:int=4, p_drop:float=0.1, top_k:int=8):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.dh = d_model // n_heads
        self.top_k = top_k
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(p_drop)
        self.norm = nn.LayerNorm(d_model)

    def _corr_topk(self, q_mean:torch.Tensor, k_mean:torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """q_mean, k_mean: [B,H,T] -> return (lags [B,H,K], weights [B,H,K])"""
        B,H,T = q_mean.shape
        # FFT-based circular cross-correlation: irfft(fft(q)*conj(fft(k)))
        f_q = torch.fft.rfft(q_mean, dim=-1)
        f_k = torch.fft.rfft(k_mean, dim=-1)
        r = torch.fft.irfft(f_q * torch.conj(f_k), n=T, dim=-1)  # [B,H,T]
        r[..., 0] = -1e9  # exclude zero lag
        K = min(self.top_k, max(1, T-1))
        vals, idx = torch.topk(r, k=K, dim=-1)    # [B,H,K]
        w = torch.softmax(vals, dim=-1)           # [B,H,K]
        return idx, w

    def _roll_gather(self, v:torch.Tensor, lags:torch.Tensor, w:torch.Tensor) -> torch.Tensor:
        """v: [B,H,T,Dh], lags: [B,H,K], w: [B,H,K] -> [B,H,T,Dh] aggregated"""
        B,H,T,Dh = v.shape
        K = lags.shape[-1]
        out = torch.zeros_like(v)
        for i in range(K):
            lag_i = lags[..., i]  # [B,H]
            w_i = w[..., i].unsqueeze(-1).unsqueeze(-1)  # [B,H,1,1]
            # roll along time for each (b,h)
            rolled = []
            for b in range(B):
                rolled_h = []
                for h in range(H):
                    rolled_h.append(torch.roll(v[b,h], shifts=-int(lag_i[b,h].item()), dims=0))
                rolled.append(torch.stack(rolled_h, dim=0))
            rolled = torch.stack(rolled, dim=0)  # [B,H,T,Dh]
            out = out + w_i * rolled
        return out

    def forward(self, x:torch.Tensor, memory:torch.Tensor=None) -> torch.Tensor:
        # x: [B,T,D]; memory: [B,T,D] or None
        B,T,D = x.shape
        x_n = self.norm(x)
        q = self.q_proj(x_n)
        if memory is None:
            k = self.k_proj(x_n)
            v = self.v_proj(x_n)
        else:
            mem_n = self.norm(memory)
            k = self.k_proj(mem_n)
            v = self.v_proj(mem_n)
        # split heads -> [B,H,T,Dh]
        q = q.view(B, T, self.h, self.dh).permute(0,2,1,3)
        k = k.view(B, T, self.h, self.dh).permute(0,2,1,3)
        v = v.view(B, T, self.h, self.dh).permute(0,2,1,3)
        # mean across Dh to get a scalar series per head
        q_mean = q.mean(dim=-1)  # [B,H,T]
        k_mean = k.mean(dim=-1)  # [B,H,T]
        lags, w = self._corr_topk(q_mean, k_mean)  # [B,H,K]
        agg = self._roll_gather(v, lags, w)        # [B,H,T,Dh]
        # concat heads
        agg = agg.permute(0,2,1,3).contiguous().view(B, T, D)
        out = self.o_proj(self.dropout(agg))
        return x + out

class EncoderLayer(nn.Module):
    def __init__(self, d_model:int, n_heads:int, dim_ff:int, p_drop:float, top_k:int, decomp_kernel:int):
        super().__init__()
        self.decomp1 = SeriesDecomp(d_model, decomp_kernel)
        self.ac = AutoCorrelationMHSA(d_model, n_heads, p_drop, top_k)
        self.decomp2 = SeriesDecomp(d_model, decomp_kernel)
        self.ff = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, dim_ff), nn.GELU(), nn.Dropout(p_drop),
            nn.Linear(dim_ff, d_model), nn.Dropout(p_drop)
        )
    def forward(self, x):  # [B,T,D]
        s, t = self.decomp1(x)
        s = self.ac(s)              # self-corr on seasonal
        x = s + t
        s, t = self.decomp2(x)
        x = s + t
        x = x + self.ff(x)
        return x

class DecoderLayer(nn.Module):
    def __init__(self, d_model:int, n_heads:int, dim_ff:int, p_drop:float, top_k:int, decomp_kernel:int):
        super().__init__()
        self.decomp1 = SeriesDecomp(d_model, decomp_kernel)
        self.self_ac = AutoCorrelationMHSA(d_model, n_heads, p_drop, top_k)
        self.cross_ac = AutoCorrelationMHSA(d_model, n_heads, p_drop, top_k)
        self.decomp2 = SeriesDecomp(d_model, decomp_kernel)
        self.ff = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, dim_ff), nn.GELU(), nn.Dropout(p_drop),
            nn.Linear(dim_ff, d_model), nn.Dropout(p_drop)
        )
    def forward(self, x, memory):  # x: [B,T,D], memory: [B,T,D]
        s, t = self.decomp1(x)
        s = self.self_ac(s)            # self-corr in decoder
        s = self.cross_ac(s, memory)   # cross-corr with encoder memory
        x = s + t
        s, t = self.decomp2(x)
        x = s + t
        x = x + self.ff(x)
        return x

class Encoder(nn.Module):
    def __init__(self, d_model:int, n_heads:int, dim_ff:int, p_drop:float, top_k:int, decomp_kernel:int, n_layers:int=2):
        super().__init__()
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, dim_ff, p_drop, top_k, decomp_kernel) for _ in range(n_layers)
        ])
    def forward(self, x):
        for lyr in self.layers:
            x = lyr(x)
        return x

class Decoder(nn.Module):
    def __init__(self, d_model:int, n_heads:int, dim_ff:int, p_drop:float, top_k:int, decomp_kernel:int, n_layers:int=2):
        super().__init__()
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, dim_ff, p_drop, top_k, decomp_kernel) for _ in range(n_layers)
        ])
    def forward(self, x, memory):
        for lyr in self.layers:
            x = lyr(x, memory)
        return x

class AutoformerFull(nn.Module):
    def __init__(self, input_dim:int, patch_len:int, num_patches:int,
                 d_model:int, n_heads:int, dim_ff:int, p_drop:float,
                 top_k:int, decomp_kernel:int, pred_len:int):
        super().__init__()
        self.pred_len = pred_len
        self.patch_len = patch_len
        self.num_patches = num_patches
        self.in_proj = nn.Linear(input_dim, d_model)
        self.drop = nn.Dropout(p_drop)
        self.encoder = Encoder(d_model, n_heads, dim_ff, p_drop, top_k, decomp_kernel, n_layers=2)
        self.decoder = Decoder(d_model, n_heads, dim_ff, p_drop, top_k, decomp_kernel, n_layers=2)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x_p):  # x_p: [B,P,L,F]
        B,P,L,F = x_p.shape
        T = P*L
        x = x_p.reshape(B, T, F)
        x = self.drop(self.in_proj(x))  # [B,T,D]

        # Encoder: full T
        mem = self.encoder(x)           # [B,T,D]

        # Decoder input: last (T - pred_len) tokens + zeros(pred_len)
        label_len = T - self.pred_len
        dec_in = torch.zeros(B, T, mem.size(-1), device=x.device, dtype=x.dtype)
        dec_in[:, :label_len, :] = x[:, -label_len:, :]
        # last pred_len steps remain zeros as placeholders

        dec_out = self.decoder(dec_in, mem)    # [B,T,D]
        out = self.head(dec_out[:, -self.pred_len:, :])  # [B,pred_len,1]
        return out

# =========================
# 3) Training / Evaluation
# =========================

def cosine_warmup_lr(optimizer, base_lr, epoch, warmup_epochs, total_epochs):
    if epoch < warmup_epochs:
        lr = base_lr * float(epoch + 1) / float(warmup_epochs)
    else:
        t = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        lr = 0.5 * base_lr * (1 + math.cos(math.pi * t))
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr


def train_eval_autoformer_full(ckpt_dir=CKPT_DIR, patience=PATIENCE):
    model = AutoformerFull(
        input_dim=X_train_p.shape[-1],
        patch_len=PATCH_SIZE,
        num_patches=NUM_PATCH,
        d_model=D_MODEL, n_heads=N_HEADS, dim_ff=DIM_FF, p_drop=P_DROP,
        top_k=TOP_K, decomp_kernel=DECOMP_KERNEL, pred_len=PRED_LEN
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    crit = nn.HuberLoss(delta=1.0)

    best_val = float("inf"); bad = 0
    ckpt = os.path.join(ckpt_dir, f"ckpt_autoformer_full_F{X_train_p.shape[-1]}_L{WINDOW}_PL{PRED_LEN}.pth")

    for epoch in range(1, EPOCHS+1):
        curr_lr = cosine_warmup_lr(opt, LR, epoch-1, WARMUP_EPOCHS, EPOCHS)
        # ---- train ----
        model.train()
        for xb, db in train_loader:  # xb:[B,P,L,F] db:[B,PL,1]
            xb, db = xb.to(device), db.to(device)
            opt.zero_grad()
            d_hat = model(xb)
            loss = crit(d_hat, db)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # ---- val ----
        model.eval()
        with torch.no_grad():
            vpred, vtrue = [], []
            for xb, db in val_loader:
                xb, db = xb.to(device), db.to(device)
                vpred.append(model(xb).cpu().numpy())
                vtrue.append(db.cpu().numpy())
            vp = np.vstack(vpred); vt = np.vstack(vtrue)
            val_rmse = np.sqrt(mean_squared_error(vt.reshape(-1,1), vp.reshape(-1,1)))
        print(f"[autoformer-full] Epoch {epoch:03d} | LR={curr_lr:.5f} | Val RMSE(delta, scaled): {val_rmse:.4f}")

        if val_rmse < best_val:
            best_val = val_rmse
            torch.save(model.state_dict(), ckpt)
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print("[autoformer-full] Early stopping ✅"); break

    # ---- Test: inverse-transform to Celsius ----
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    with torch.no_grad():
        X_test_t = torch.tensor(X_test_p, dtype=torch.float32).to(device)
        d_hat_s = model(X_test_t).cpu().numpy()       # [N_test, PL, 1]

    # inverse scale
    d_hat = sd.inverse_transform(d_hat_s.reshape(-1,1)).reshape(d_hat_s.shape)
    d_true = d_test.reshape(d_hat.shape)

    # reconstruct y over horizon by cumulative sum from y_curr
    def reconstruct_seq(y_curr, deltas):
        # y_curr: [N,1], deltas: [N,PL,1] -> [N,PL,1]
        y_seq = []
        for i in range(deltas.shape[1]):
            cum = deltas[:, :i+1, :].sum(axis=1, keepdims=True)  # [N,1,1]
            y_seq.append(y_curr + cum[:,0,:])
        y_seq = np.stack(y_seq, axis=1)  # [N,PL,1]
        return y_seq

    y_hat_seq   = reconstruct_seq(ycurr_test, d_hat)
    y_true_seq  = reconstruct_seq(ycurr_test, d_true)

    # metrics: per-step + average + final-step
    rmse_per = []
    mae_per  = []
    for t in range(PRED_LEN):
        rmse_per.append(np.sqrt(mean_squared_error(y_true_seq[:,t,:], y_hat_seq[:,t,:])))
        mae_per.append(mean_absolute_error(y_true_seq[:,t,:], y_hat_seq[:,t,:]))
    rmse_avg = float(np.mean(rmse_per))
    mae_avg  = float(np.mean(mae_per))

    print("=== Autoformer-Full Test (°C) ===")
    for t in range(PRED_LEN):
        print(f"t+{t+1:02d} | RMSE={rmse_per[t]:.2f} | MAE={mae_per[t]:.2f}")
    print(f"AVG  | RMSE={rmse_avg:.2f} | MAE={mae_avg:.2f}")

    return {
        "per_step_rmse": rmse_per,
        "per_step_mae": mae_per,
        "avg_rmse": rmse_avg,
        "avg_mae": mae_avg,
        "ckpt": ckpt,
    }


if __name__ == "__main__":
    results = train_eval_autoformer_full()
    print("Saved checkpoint:", results["ckpt"])


# [autoformer-full] Epoch 039 | LR=0.00186 | Val RMSE(delta, scaled): 1.0916
# [autoformer-full] Epoch 040 | LR=0.00185 | Val RMSE(delta, scaled): 1.0833
# [autoformer-full] Epoch 041 | LR=0.00185 | Val RMSE(delta, scaled): 1.0549
# [autoformer-full] Epoch 042 | LR=0.00184 | Val RMSE(delta, scaled): 1.0601
# [autoformer-full] Early stopping ✅
# === Autoformer-Full Test (°C) ===
# t+01 | RMSE=0.83 | MAE=0.51
# t+02 | RMSE=1.66 | MAE=1.02
# t+03 | RMSE=2.48 | MAE=1.51
# t+04 | RMSE=3.30 | MAE=2.01
# t+05 | RMSE=4.13 | MAE=2.50
# t+06 | RMSE=4.97 | MAE=3.00
# AVG  | RMSE=2.89 | MAE=1.76
# Saved checkpoint: ./ckpt_autoformer_full_F4_L60_PL6.pth