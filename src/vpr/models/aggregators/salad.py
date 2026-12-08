"""Salad (Soft-Assign) pooling."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinkhorn_log(scores, log_cluster_mass, log_feature_mass, num_iters=3):
    u = torch.zeros_like(scores[:, :, 0])  # [B, m + 1]: one correction per cluster
    v = torch.zeros_like(scores[:, 0, :])  # [B, n]: one correction per local feature
    for _ in range(num_iters):
        u = log_cluster_mass - torch.logsumexp(scores + v[:, None, :], dim=2)
        v = log_feature_mass - torch.logsumexp(scores + u[:, :, None], dim=1)
    return scores + u[:, :, None] + v[:, None, :]


class Salad(torch.nn.Module):
    # [B, C, H, W] feature map -> [B, num_clusters * cluster_dim (+ token_dim)]."""

    def __init__(
        self,
        in_channels,
        num_clusters=64,
        cluster_dim=128,
        token_dim=256,
        hidden_dim=512,
        dropout=0.3,
        sinkhorn_iters=3,
        use_global_token=False,
    ):
        super().__init__()
        self.num_clusters = num_clusters
        self.cluster_dim = cluster_dim
        self.sinkhorn_iters = sinkhorn_iters
        self.use_global_token = use_global_token

        self.score = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1),
            nn.Dropout(dropout),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, num_clusters, 1),
        )
        self.cluster_features = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1),
            nn.Dropout(dropout),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, cluster_dim, 1),
        )

        self.dust_bin = nn.Parameter(torch.tensor(1.0))
        if use_global_token:
            self.token_features = nn.Sequential(
                nn.Linear(in_channels, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, token_dim),
            )
        self.out_dim = num_clusters * cluster_dim + (token_dim if use_global_token else 0)

    def forward(self, features):
        batch, _, height, width = features.shape
        n, m = height * width, self.num_clusters
        if n <= m:
            raise ValueError(
                f"SALAD needs more local features than clusters, got n={n} (feature map "
                f"{height}x{width}) and m={m}: the dustbin mass n - m must be positive."
            )

        local = self.cluster_features(features).flatten(2)
        scores = self.score(features).flatten(2).float()
        dustbin = self.dust_bin.float().expand(batch, 1, n)
        scores = torch.cat([scores, dustbin], dim=1)

        log_cluster_mass = torch.zeros(m + 1, device=features.device)
        log_cluster_mass[-1] = math.log(n - m)
        log_feature_mass = torch.zeros(n, device=features.device)
        assignment = sinkhorn_log(
            scores, log_cluster_mass, log_feature_mass, self.sinkhorn_iters
        ).exp()
        assignment = assignment[:, :m, :]  # drop the dustbin row -> P, [B, m, n]


        aggregated = torch.bmm(local, assignment.transpose(1, 2).to(local.dtype))  # [B, l, m]
        aggregated = F.normalize(aggregated, p=2, dim=1).flatten(1)

        if not self.use_global_token:
            return aggregated  # VPRModel applies the final L2 normalisation
        token = self.token_features(features.mean(dim=(2, 3)))  # [B, token_dim]
        return torch.cat([F.normalize(token, p=2, dim=1), aggregated], dim=1)
