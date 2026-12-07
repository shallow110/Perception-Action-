

import math

import torch
from torch import nn

from .causal_summary import SUMMARY_DIM
from .direct_model_types import BELIEF_DIM
from .graph_layer import GraphLayer


class SequentialBeliefGraphPolicy(nn.Module):










    node_names = (
        "causal_inertial_perception",
        "clock_navigation",
        "executed_control_memory",
        "probabilistic_navigation_belief",
        "belief_uncertainty",
        "gnc_window_generator",
    )

    def __init__(self, hidden, ensemble, mode_count):
        super().__init__()
        self.hidden = int(hidden)
        self.ensemble = int(ensemble)
        self.mode_count = int(mode_count)
        self.register_buffer("summary_mean", torch.zeros(SUMMARY_DIM))
        self.register_buffer("summary_scale", torch.ones(SUMMARY_DIM))
        self.summary_encoder = nn.Sequential(
            nn.Linear(SUMMARY_DIM, 128), nn.SiLU(), nn.LayerNorm(128),
            nn.Linear(128, hidden), nn.SiLU(), nn.LayerNorm(hidden),
        )
        self.navigation_encoder = nn.Sequential(
            nn.Linear(12, hidden), nn.SiLU(), nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.control_encoder = nn.Sequential(
            nn.Linear(3, hidden), nn.SiLU(), nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.phase_residual_head = nn.Sequential(
            nn.Linear(SUMMARY_DIM + 12 + 2, 96), nn.LayerNorm(96), nn.SiLU(),
            nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 2),
        )

        with torch.no_grad():
            nn.init.zeros_(self.phase_residual_head[-1].weight)
            self.phase_residual_head[-1].bias.copy_(torch.tensor([0.0, 3.0]))
        self.belief_gru = nn.GRU(3 * hidden, 2 * hidden, batch_first=True)
        self.belief_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * hidden, 2 * hidden), nn.SiLU(),
                    nn.Linear(2 * hidden, 2 * BELIEF_DIM),
                )
                for _ in range(self.ensemble)
            ]
        )
        self.belief_encoder = nn.Sequential(
            nn.Linear(BELIEF_DIM, hidden), nn.SiLU(), nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.uncertainty_encoder = nn.Sequential(
            nn.Linear(BELIEF_DIM, hidden), nn.SiLU(), nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.decision_token = nn.Parameter(torch.zeros(hidden))

        adjacency = torch.zeros(6, 6, dtype=torch.float32)
        edges = [
            (0, 3), (1, 3), (2, 3),
            (3, 4),
            (0, 5), (1, 5), (2, 5), (3, 5), (4, 5),
            (5, 2),
        ]
        for source, target in edges:
            adjacency[target, source] = 1.0
        adjacency.fill_diagonal_(1.0)
        self.graph1 = GraphLayer(hidden, adjacency)
        self.graph2 = GraphLayer(hidden, adjacency)

        context_size = 3 * hidden
        self.actor_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(context_size + 2 * BELIEF_DIM, 192),
                    nn.SiLU(), nn.LayerNorm(192),
                    nn.Linear(192, 192), nn.SiLU(),
                    nn.Linear(192, self.mode_count),
                )
                for _ in range(self.ensemble)
            ]
        )


        self.uncertainty_basis = nn.Sequential(
            nn.Linear(context_size, 128), nn.SiLU(),
            nn.Linear(128, self.mode_count * 4),
        )
        with torch.no_grad():
            nn.init.zeros_(self.uncertainty_basis[-1].weight)
            nn.init.zeros_(self.uncertainty_basis[-1].bias)

    def set_summary_normalization(self, mean, scale):
        if mean.shape[-1] != SUMMARY_DIM or scale.shape[-1] != SUMMARY_DIM:
            raise ValueError("invalid causal-summary normalization")
        self.summary_mean.copy_(mean.to(self.summary_mean))
        self.summary_scale.copy_(scale.to(self.summary_scale).clamp_min(1e-4))

    def initial_hidden(self, batch_size, device=None, dtype=None):
        parameter = next(self.parameters())
        return torch.zeros(
            1, int(batch_size), 2 * self.hidden,
            device=parameter.device if device is None else device,
            dtype=parameter.dtype if dtype is None else dtype,
        )

    def estimate_phase(
        self, causal_summary, mission, normalized_reference, observer_phase,
    ):

        normalized_summary = (
            causal_summary - self.summary_mean.to(causal_summary)
        ) / self.summary_scale.to(causal_summary)
        observer_phase = observer_phase / observer_phase.norm(
            dim=-1, keepdim=True
        ).clamp_min(1e-6)
        raw_phase_residual = self.phase_residual_head(
            torch.cat(
                [normalized_summary, mission, normalized_reference, observer_phase],
                dim=-1,
            )
        )
        phase_residual = raw_phase_residual / raw_phase_residual.norm(
            dim=-1, keepdim=True
        ).clamp_min(1e-6)
        corrected_phase = torch.stack(
            [
                observer_phase[..., 0] * phase_residual[..., 1]
                + observer_phase[..., 1] * phase_residual[..., 0],
                observer_phase[..., 1] * phase_residual[..., 1]
                - observer_phase[..., 0] * phase_residual[..., 0],
            ],
            dim=-1,
        )
        return {
            "normalized_summary": normalized_summary,
            "observer_phase": observer_phase,
            "phase_residual": phase_residual,
            "corrected_phase": corrected_phase,
        }

    def forward(
        self, causal_summary, mission, normalized_reference, normalized_control,
        observer_phase, hidden=None,
    ):
        phase_output = self.estimate_phase(
            causal_summary, mission, normalized_reference, observer_phase
        )
        normalized_summary = phase_output["normalized_summary"]
        summary_node = self.summary_encoder(normalized_summary)
        navigation_node = self.navigation_encoder(
            torch.cat([normalized_reference, mission], dim=-1)
        )
        control_node = self.control_encoder(normalized_control)
        observer_phase = phase_output["observer_phase"]
        phase_residual = phase_output["phase_residual"]
        corrected_phase = phase_output["corrected_phase"]
        recurrent_input = torch.cat(
            [summary_node, navigation_node, control_node], dim=-1
        )
        recurrent, next_hidden = self.belief_gru(recurrent_input, hidden)

        raw = torch.stack([head(recurrent) for head in self.belief_heads], dim=0)
        member_mean, member_logvar = raw.chunk(2, dim=-1)
        member_mean = member_mean.clone()
        member_mean[..., 9:11] = corrected_phase.unsqueeze(0)
        member_logvar = member_logvar.clamp(-8.0, 3.0)
        belief_mean = member_mean.mean(dim=0)
        belief_epistemic_variance = member_mean.var(dim=0, unbiased=False)
        belief_aleatoric_variance = member_logvar.exp().mean(dim=0)
        belief_total_sigma = (
            belief_epistemic_variance + belief_aleatoric_variance
        ).clamp_min(1e-8).sqrt()

        belief_node = self.belief_encoder(belief_mean)
        uncertainty_node = self.uncertainty_encoder(
            torch.log1p(belief_total_sigma)
        )
        decision_node = self.decision_token.view(1, 1, -1).expand_as(summary_node)
        nodes = torch.stack(
            [
                summary_node, navigation_node, control_node, belief_node,
                uncertainty_node, decision_node,
            ],
            dim=2,
        )
        nodes = self.graph2(self.graph1(nodes))
        context = torch.cat([nodes[:, :, 0], nodes[:, :, 3], nodes[:, :, 5]], dim=-1)
        member_logits = torch.stack(
            [
                head(
                    torch.cat(
                        [context, member_mean[index], (0.5 * member_logvar[index]).exp()],
                        dim=-1,
                    )
                )
                for index, head in enumerate(self.actor_heads)
            ],
            dim=0,
        )
        mean_logits = member_logits.mean(dim=0)
        mean_probability = torch.softmax(mean_logits, dim=-1)
        categorical_entropy = -(
            mean_probability * torch.log(mean_probability.clamp_min(1e-7))
        ).sum(dim=-1) / math.log(float(self.mode_count))
        member_probability = torch.softmax(member_logits, dim=-1)
        mode_epistemic = member_probability.var(dim=0, unbiased=False).mean(dim=-1)
        risk_features = torch.stack(
            [
                belief_epistemic_variance.mean(dim=-1),
                belief_aleatoric_variance.mean(dim=-1),
                categorical_entropy,
                mode_epistemic,
            ],
            dim=-1,
        )
        uncertainty_basis = self.uncertainty_basis(context).reshape(
            *context.shape[:-1], self.mode_count, 4
        )
        uncertainty_adjustment = (
            uncertainty_basis * risk_features.unsqueeze(-2)
        ).sum(dim=-1)
        fused_logits = mean_logits + uncertainty_adjustment
        return {
            "nodes": nodes,
            "context": context,
            "member_belief_mean": member_mean,
            "member_belief_logvar": member_logvar,
            "belief_mean": belief_mean,
            "belief_epistemic_variance": belief_epistemic_variance,
            "belief_aleatoric_variance": belief_aleatoric_variance,
            "belief_total_sigma": belief_total_sigma,
            "member_logits": member_logits,
            "mean_logits": mean_logits,
            "fused_logits": fused_logits,
            "categorical_entropy": categorical_entropy,
            "mode_epistemic": mode_epistemic,
            "risk_features": risk_features,
            "uncertainty_basis": uncertainty_basis,
            "uncertainty_adjustment": uncertainty_adjustment,
            "observer_phase": observer_phase,
            "phase_residual": phase_residual,
            "corrected_phase": corrected_phase,
            "hidden": next_hidden,
        }
