"""Six-site residual five-second PV forecast and its supervised initialization."""

import torch
from torch import nn

from hpt.config import CHECKPOINTS


def tensor(a):
    return torch.as_tensor(a, dtype=torch.float32)


class Forecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(66, 64), nn.SiLU(), nn.Linear(64, 30))

    def forward(self, h):
        latest = h[:, -1:]
        x = torch.cat((latest, 5 * (h[:, 1:] - h[:, :-1])), 1)
        return (latest + 0.35 * self.net(x.flatten(1)).tanh().reshape(-1, 5, 6)).clamp(
            0, 1
        )


def forecast_net(path=CHECKPOINTS / "initial/init_11.pt"):
    net = Forecaster()
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["fore"])
    return net.eval()


class RampForecaster(nn.Module):
    """Direct five-step residuals from ten observed ramps and current PV."""

    def __init__(self, temporal):
        super().__init__()
        self.temporal = temporal
        if temporal:
            self.encoder = nn.Sequential(
                nn.Conv1d(6, 24, 3),
                nn.SiLU(),
                nn.Conv1d(24, 24, 3, dilation=2),
                nn.SiLU(),
            )
        self.readout = nn.Linear(102 if temporal else 66, 30)
        nn.init.zeros_(self.readout.bias)

    def encode(self, h):
        ramps = 5 * h.diff(dim=1)
        z = self.encoder(ramps.transpose(1, 2)) if self.temporal else ramps
        return torch.cat((h[:, -1], z.flatten(1)), 1)

    def point(self, h, encoded):
        raw = self.readout(encoded)
        return (h[:, -1:] + 0.35 * raw.tanh().view(-1, 5, 6)).clamp(0, 1)

    def forward(self, h):
        return self.point(h, self.encode(h))


def build_pv(kind):
    if kind == "mlp":
        return Forecaster()
    if kind not in ("linear", "tcn"):
        raise ValueError(kind)
    return RampForecaster(kind == "tcn")
