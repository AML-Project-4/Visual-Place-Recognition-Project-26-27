"""NetVLAD pooling."""

import torch
import torch.nn.functional as F
import numpy as np
from sklearn.cluster import KMeans


class NetVLAD(torch.nn.Module):
    def __init__(self, in_channels, num_clusters=64, normalize_input=True, vladv2=True):
        super().__init__()

        self.num_clusters = num_clusters
        self.out_dim = num_clusters * in_channels
        self.dim = in_channels

        self.alpha = 0
        self.vladv2 = vladv2
        self.normalize_input = normalize_input

        self.conv = torch.nn.Conv2d(in_channels, num_clusters, kernel_size=1, bias=vladv2)

        self.centroids = torch.nn.Parameter(torch.rand(num_clusters, in_channels))

    def init_params(self, traindescs, seed=42):
       
        if self.conv.bias is None:
            raise ValueError("This initialization requires vladv2=True")

        # K-means clustering
        kmeans = KMeans(
            n_clusters=self.num_clusters,
            n_init=10,
            random_state=seed
        )

        kmeans.fit(traindescs)
        clsts = kmeans.cluster_centers_

        # Squared distances to cluster centers
        distances_sq = kmeans.transform(traindescs) ** 2

        # Find the two nearest centers per descriptor
        nearest_two = np.partition(
            distances_sq, 1, axis=1
        )[:, :2]

        # Estimate assignment sharpness
        gap = np.mean(
            nearest_two[:, 1] - nearest_two[:, 0]
        )

        self.alpha = float(
            -np.log(0.01) / max(gap, 1e-6)
        )

        # Convert cluster centers to a PyTorch tensor
        centers = torch.as_tensor(
            clsts,
            dtype=self.centroids.dtype,
            device=self.centroids.device
        )

        # Initialize trainable parameters
        with torch.no_grad():

            self.centroids.copy_(centers)

            self.conv.weight.copy_(
                (2 * self.alpha * centers)
                .unsqueeze(-1)
                .unsqueeze(-1)
            )

            self.conv.bias.copy_(
                -self.alpha * centers.square().sum(dim=1)
            )
    
    def forward(self, features):
        B, C, H, W = features.shape

        # Input descriptor normalization
        if self.normalize_input:
            features = F.normalize(features, p=2, dim=1)

        # Calculate cluster assignment scores
        assignment = self.conv(features)

        # Flatten spatial dimensions
        assignment = assignment.reshape(B, self.num_clusters, H * W)

        # Soft assignment across clusters
        assignment = F.softmax(assignment, dim=1)

        # Flatten local descriptors
        features = features.reshape(B, C, H * W)

        vlad = torch.bmm(assignment, features.transpose(1, 2))

        vlad = vlad - (assignment.sum(dim=-1, keepdim=True) * self.centroids.unsqueeze(0))
        
        # Intra-normalization
        vlad = F.normalize(vlad, p=2, dim=2)

        # Flatten
        vlad = vlad.reshape(B, -1)

        # Global L2 normalization
        vlad = F.normalize(vlad, p=2, dim=1)

        return vlad