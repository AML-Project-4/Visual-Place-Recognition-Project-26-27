import torch

def contrastive_loss(descriptors, labels, margin=0.5):
    descriptors = descriptors.float()
    similarity = descriptors @ descriptors.T
    
    same_place = labels[:, None] == labels[None, :]                     # [N, N] bool
    upper = torch.triu(torch.ones_like(same_place), diagonal=1)         # diagonal and upper triangle, so we don't double count pairs
    positive_mask = same_place & upper         # same place, different image
    negative_mask = ~same_place & upper        # different places    
        
    # Using avg to avoid exploding loss
    loss = 0.0
    positive_term = -similarity[positive_mask].mean()
    negative = torch.clamp(similarity[negative_mask] - margin, min=0)
    negative_term = negative.mean()  # averaged over all negative pairs, including those already beyond the margin
    loss = positive_term + negative_term
    
    return loss