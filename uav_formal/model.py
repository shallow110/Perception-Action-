from pathlib import Path

import torch
from torch import nn

from common.graph import GraphLayer


IMU_SCALE_VALUES = (1.5, 1.5, 9.81, 0.35, 0.35, 0.4)
IMU_SCALE = torch.tensor(IMU_SCALE_VALUES, dtype=torch.float32)
ACTION_SCALE = torch.tensor([3.3, 3.3, 2.2, 1.25], dtype=torch.float32)
SUMMARY_DIM = 54
CONTEXT_DIM = 30


class DirectFlightPolicy(nn.Module):
    def __init__(self, width=40):
        super().__init__()
        self.width = int(width)
        self.imu = nn.GRU(6, width, 2, batch_first=True)
        self.statistics = self.encoder(SUMMARY_DIM, width)
        self.task = self.encoder(CONTEXT_DIM, width)
        self.executed = self.encoder(4, width)
        self.recurrent = nn.GRU(3 * width, 2 * width, batch_first=True)
        self.decision = self.encoder(2 * width, width)
        self.belief_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 18))
            for _ in range(3)
        ])
        self.belief_node = self.encoder(9, width)
        self.uncertainty_node = self.encoder(9, width)
        adjacency = torch.tensor([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 1],
            [1, 1, 1, 1, 0, 0],
            [0, 0, 0, 1, 1, 0],
            [1, 1, 1, 1, 1, 1],
        ], dtype=torch.float32)
        self.graph = nn.Sequential(GraphLayer(width, adjacency), GraphLayer(width, adjacency))
        self.actors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(3 * width + 18, 2 * width),
                nn.SiLU(),
                nn.Linear(2 * width, width),
                nn.SiLU(),
                nn.Linear(width, 4),
            )
            for _ in range(3)
        ])
        self.uncertainty_adjustment = nn.Sequential(
            nn.Linear(3 * width + 9, width), nn.SiLU(), nn.Linear(width, 4)
        )
        for head in (*self.actors, self.uncertainty_adjustment):
            nn.init.normal_(head[-1].weight, std=0.008)
            nn.init.zeros_(head[-1].bias)

    @staticmethod
    def encoder(size, width):
        return nn.Sequential(
            nn.Linear(size, 2 * width), nn.SiLU(), nn.Linear(2 * width, width), nn.LayerNorm(width)
        )

    def forward(self, imu_window, imu_summary, task_context, previous_control, hidden=None):
        batch, steps, samples, channels = imu_window.shape
        if channels != 6:
            raise ValueError("uav policy expects six-axis IMU windows")
        _, inertia = self.imu(imu_window.reshape(batch * steps, samples, channels))
        inertial = inertia[-1].reshape(batch, steps, -1)
        summary = inertial + self.statistics(imu_summary)
        task = self.task(task_context)
        executed = self.executed(previous_control)
        recurrent, hidden = self.recurrent(torch.cat((summary, task, executed), dim=-1), hidden)
        heads = torch.stack([head(recurrent) for head in self.belief_heads])
        means, logvars = heads.chunk(2, dim=-1)
        logvars = logvars.clamp(-5.0, 2.0)
        mean = means.mean(dim=0)
        sigma = (means.var(dim=0, unbiased=False) + logvars.exp().mean(dim=0) + 1e-6).sqrt()
        nodes = self.graph(torch.stack((summary, task, executed,
                                        self.belief_node(mean),
                                        self.uncertainty_node(sigma.log1p()),
                                        self.decision(recurrent)), dim=2))
        fused = torch.cat((nodes[:, :, 0], nodes[:, :, 3], nodes[:, :, 5]), dim=-1)
        members = torch.stack([
            head(torch.cat((fused, estimate, sigma), dim=-1))
            for head, estimate in zip(self.actors, means)
        ])
        adjustment = self.uncertainty_adjustment(torch.cat((fused, sigma), dim=-1))
        action = torch.tanh(members.mean(dim=0) + 0.10 * torch.tanh(adjustment))
        return {
            "action": action,
            "hidden": hidden,
            "member_actions": torch.tanh(members),
            "adjustment": adjustment,
            "belief_members": means,
            "belief_mean": mean,
            "belief_logvars": logvars,
        }


def load_checkpoint(path, device="cpu"):
    payload = torch.load(Path(path), map_location=device)
    model = DirectFlightPolicy(int(payload.get("width", 40))).to(device)
    state = payload.get("weights", payload.get("state_dict"))
    if state is None:
        raise ValueError("checkpoint does not contain network weights")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, payload
