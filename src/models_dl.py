"""Deep-learning suite of Sec. 4.2.2 / Appendix B (Table B.3), in PyTorch.

Notation from the paper: 1DCNN(N, K, S) has N filters, kernel K and stride S
measured in *bits*; on byte features K and S are divided by 8 so that the
kernels cover equivalent packet regions. All models end with
Dense(32) -> Dropout(0.2) -> Dense(n_events) with sigmoid outputs, use ReLU
hidden activations (tanh inside LSTMs) and L1 regularisation of 1e-5.

Interpretation notes (the paper does not fully specify these):
* 1DCNN16/32/64 stack three conv layers. Applying stride 16 in every layer would
  collapse the sequence, so the stride is applied in the first layer only; the
  2nd/3rd layers use kernel K/16 (same bit span, in first-layer positions),
  stride 1 and 'same' padding.
* LSTM models apply Dense(128) to each packet (time step) before the LSTM; the
  last hidden state is passed to the head.
* 1DCNN-LSTM applies the convolution within each packet (shared across time
  steps), then Dense(128) per packet, then LSTM(128) over packets.
"""
import torch
from torch import nn

DL_MODELS = ["DNN", "1DCNN16", "1DCNN32", "1DCNN64", "LSTM", "LSTM2", "1DCNN-LSTM"]


def head(in_dim, n_out):
    return nn.Sequential(nn.Linear(in_dim, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, n_out))


class DNN(nn.Module):
    def __init__(self, W, F, n_out):
        super().__init__()
        layers, d = [], W * F
        for _ in range(6):
            layers += [nn.Linear(d, 64), nn.ReLU()]
            d = 64
        self.body = nn.Sequential(*layers)
        self.head = head(64, n_out)

    def forward(self, x):                       # x: (B, W, F)
        return self.head(self.body(x.flatten(1)))


class CNN1D(nn.Module):
    def __init__(self, W, F, n_out, kernel_bits, unit):
        super().__init__()
        k, s = kernel_bits // unit, 16 // unit
        k2 = max(1, kernel_bits // 16)
        self.body = nn.Sequential(
            nn.Conv1d(1, 128, k, stride=s), nn.ReLU(), nn.BatchNorm1d(128),
            nn.Conv1d(128, 128, k2, stride=1, padding="same"), nn.ReLU(), nn.BatchNorm1d(128),
            nn.Conv1d(128, 128, k2, stride=1, padding="same"), nn.ReLU(), nn.BatchNorm1d(128),
        )
        L = (W * F - k) // s + 1
        self.head = head(128 * L, n_out)

    def forward(self, x):
        return self.head(self.body(x.flatten(1).unsqueeze(1)).flatten(1))


class LSTMNet(nn.Module):
    def __init__(self, W, F, n_out, stacked=False):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(F, 128), nn.ReLU())
        self.lstm1 = nn.LSTM(128, 64, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.lstm2 = nn.LSTM(64, 64, batch_first=True) if stacked else None
        self.dense = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.2))
        self.head = head(64, n_out)

    def forward(self, x):
        h, _ = self.lstm1(self.proj(x))
        h = self.drop(h)
        if self.lstm2 is not None:
            h, _ = self.lstm2(h)
            h = self.drop(h)
        return self.head(self.dense(h[:, -1]))


class CNNLSTM(nn.Module):
    def __init__(self, W, F, n_out, unit):
        super().__init__()
        k, s = 32 // unit, 16 // unit
        self.conv = nn.Sequential(nn.Conv1d(1, 256, k, stride=s), nn.ReLU(), nn.BatchNorm1d(256))
        L = (F - k) // s + 1
        self.proj = nn.Sequential(nn.Linear(256 * L, 128), nn.ReLU())
        self.lstm = nn.LSTM(128, 128, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.head = head(128, n_out)

    def forward(self, x):
        B, W, F = x.shape
        z = self.conv(x.reshape(B * W, 1, F)).flatten(1)
        h, _ = self.lstm(self.proj(z).reshape(B, W, -1))
        return self.head(self.drop(h[:, -1]))


def make_dl_model(name, W, F, n_out, encoding):
    unit = 1 if encoding == "bit" else 8
    if name == "DNN":
        return DNN(W, F, n_out)
    if name.startswith("1DCNN") and name != "1DCNN-LSTM":
        return CNN1D(W, F, n_out, int(name[5:]), unit)
    if name == "LSTM":
        return LSTMNet(W, F, n_out)
    if name == "LSTM2":
        return LSTMNet(W, F, n_out, stacked=True)
    if name == "1DCNN-LSTM":
        return CNNLSTM(W, F, n_out, unit)
    raise ValueError(name)


def l1_penalty(model):
    return sum(p.abs().sum() for n, p in model.named_parameters()
               if p.dim() > 1 and "head.3" not in n)


@torch.no_grad()
def predict_proba(model, feats, starts, W, batch=1024):
    model.eval()
    out = []
    offs = torch.arange(W)
    for i in range(0, len(starts), batch):
        idx = starts[i:i + batch, None] + offs[None, :]
        out.append(torch.sigmoid(model(feats[idx])))
    return torch.cat(out).numpy()
