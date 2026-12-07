from pathlib import Path

import torch
from torch import nn

from common.graph import GraphLayer


class VehiclePolicy(nn.Module):
    def __init__(self, features=93, actions=33, width=32, use_phase=True):
        super().__init__()
        self.features = int(features)
        self.actions = int(actions)
        self.width = int(width)
        self.use_phase = bool(use_phase)
        self.belief_dim = 5 if self.use_phase else 4
        self.register_buffer("summary_mean", torch.zeros(features))
        self.register_buffer("summary_scale", torch.ones(features))

        def encoder(size):
            return nn.Sequential(nn.Linear(size, 2 * width), nn.SiLU(),
                                 nn.Linear(2 * width, width), nn.LayerNorm(width))

        self.inertial = encoder(features)
        self.task = encoder(3)
        self.previous = encoder(1)
        if self.use_phase:
            self.phase_residual = nn.Sequential(
                nn.Linear(features + 4, 2 * width), nn.SiLU(),
                nn.LayerNorm(2 * width), nn.Linear(2 * width, 2)
            )
            with torch.no_grad():
                self.phase_residual[-1].weight.zero_()
                self.phase_residual[-1].bias.copy_(torch.tensor([0.0, 1.0]))
        self.recurrent = nn.GRU(3 * width, 2 * width, batch_first=True)
        self.belief_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * width, 2 * width), nn.SiLU(),
                          nn.Linear(2 * width, 2 * self.belief_dim))
            for _ in range(3)
        ])
        self.belief_encoding = encoder(self.belief_dim)
        self.uncertainty_encoding = encoder(self.belief_dim)
        self.decision = nn.Parameter(torch.zeros(width))
        adjacency = torch.eye(6)
        for source, target in ((0, 3), (1, 3), (2, 3), (3, 4), (0, 5),
                               (1, 5), (2, 5), (3, 5), (4, 5), (5, 2)):
            adjacency[target, source] = 1
        self.graph = nn.Sequential(GraphLayer(width, adjacency), GraphLayer(width, adjacency))
        self.actors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(3 * width + 2 * self.belief_dim, 2 * width), nn.SiLU(),
                nn.LayerNorm(2 * width), nn.Linear(2 * width, 2 * width), nn.SiLU(),
                nn.Linear(2 * width, actions)
            )
            for _ in range(3)
        ])
        self.uncertainty_basis = nn.Sequential(
            nn.Linear(3 * width, 2 * width), nn.SiLU(), nn.Linear(2 * width, actions * 4)
        )
        nn.init.zeros_(self.uncertainty_basis[-1].weight)
        nn.init.zeros_(self.uncertainty_basis[-1].bias)

    def fit_normalization(self, summary):
        self.summary_mean.copy_(summary.mean(dim=(0, 1)))
        self.summary_scale.copy_(summary.std(dim=(0, 1), unbiased=False).clamp_min(1e-4))

    def forward(self, summary, task, previous, hidden=None):
        features = (summary - self.summary_mean) / self.summary_scale
        inertial = self.inertial(features)
        task_node = self.task(task)
        previous_node = self.previous(previous)
        recurrent, hidden = self.recurrent(torch.cat((inertial, task_node, previous_node), dim=-1), hidden)
        heads = torch.stack([head(recurrent) for head in self.belief_heads])
        means, logvars = heads.chunk(2, dim=-1)
        phase = None
        if self.use_phase:
            geometric = summary[..., -7:-5]
            residual = torch.nn.functional.normalize(
                self.phase_residual(torch.cat((features, task, previous), dim=-1)), dim=-1
            )
            sin, cos = geometric.unbind(dim=-1)
            delta_sin, delta_cos = residual.unbind(dim=-1)
            phase = torch.stack((sin * delta_cos + cos * delta_sin,
                                 cos * delta_cos - sin * delta_sin), dim=-1)
            means = torch.cat((means[..., :1], phase.unsqueeze(0).expand_as(means[..., 1:3]),
                               means[..., 3:]), dim=-1)
        logvars = logvars.clamp(-8.0, 3.0)
        epistemic = means.var(dim=0, unbiased=False)
        aleatoric = logvars.exp().mean(dim=0)
        belief = self.belief_encoding(means.mean(dim=0))
        uncertainty = self.uncertainty_encoding(torch.log1p((epistemic + aleatoric).sqrt()))
        decision = self.decision.expand_as(inertial)
        nodes = self.graph(torch.stack((inertial, task_node, previous_node,
                                        belief, uncertainty, decision), dim=2))
        context = torch.cat((nodes[:, :, 0], nodes[:, :, 3], nodes[:, :, 5]), dim=-1)
        members = torch.stack([
            actor(torch.cat((context, means[index], (0.5 * logvars[index]).exp()), dim=-1))
            for index, actor in enumerate(self.actors)
        ])
        mean = members.mean(dim=0)
        probability = mean.softmax(dim=-1)
        entropy = -(probability * probability.clamp_min(1e-7).log()).sum(dim=-1)
        entropy = entropy / torch.log(torch.tensor(float(self.actions), device=summary.device))
        disagreement = members.softmax(dim=-1).var(dim=0, unbiased=False).mean(dim=-1)
        risk = torch.stack((epistemic.mean(dim=-1), aleatoric.mean(dim=-1), entropy, disagreement), dim=-1)
        basis = self.uncertainty_basis(context).reshape(*mean.shape, 4)
        adjustment = (basis * risk.unsqueeze(-2)).sum(dim=-1)
        return {
            "logits": mean + adjustment,
            "ensemble_mean": mean,
            "members": members,
            "belief": means,
            "logvar": logvars,
            "phase": phase,
            "adjustment": adjustment,
            "hidden": hidden,
        }


def load_checkpoint(path, device="cpu"):
    payload = torch.load(Path(path), map_location=device)
    settings = payload.get("settings", {})
    model = VehiclePolicy(
        features=int(payload.get("input_features", 93)),
        actions=len(payload.get("codebook", [])) or 33,
        width=int(settings.get("width", 32)),
        use_phase=bool(settings.get("use_phase", True)),
    ).to(device)
    if "summary_mean" in payload:
        model.summary_mean.copy_(payload["summary_mean"])
        model.summary_scale.copy_(payload["summary_scale"])
    model.load_state_dict(payload["weights"], strict=True)
    model.eval()
    return model, payload
