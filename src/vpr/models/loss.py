import torch

def contrastive_loss(descriptors, labels, margin=0.5):
    similarity = descriptors @ descriptors.T
    
    same_place = labels[:, None] == labels[None, :]                     # [N, N] bool
    upper = torch.triu(torch.ones_like(same_place), diagonal=1)         # diagonal and upper triangle, so we don't double count pairs
    positive_mask = same_place & ~upper         # same place, different image
    negative_mask = ~same_place                  # different places    
        
    # TODO: Explore using avg instead of sum so negative pairs don't dominate the loss (although the margin should help with that)
    loss = 0.0
    loss += torch.clamp(similarity[negative_mask] - margin, min=0).sum() 
    loss -= similarity[positive_mask].sum()
    
    return loss