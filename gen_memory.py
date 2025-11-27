
import torch

r'''
generate a tensor with `N_memory` real tensors of size `size` and bounded by [lb, ub]
'''
def gen_continuous(
    N_memory: int,
    size: tuple,
    lb = 0.0,
    ub = 1.0,
    *,
    device = None,
):
    return lb + (ub - lb) * torch.rand((N, *size), device = device)

r'''
generate a tensor with `N_memory` integer tensors of size `size` and bounded by [lb, ub]
'''
def gen_mem_continuous(
    N_memory: int,
    size: tuple,
    lb = 0,
    ub = 1,
    *,
    device = None,
):
    return torch.randint(lb, ub + 1, size = (N, *size), device = device)
    

def noisy_mem(
    V: torch.Tensor,
    mask_per: float,
    mu: float,
    sigma: float,
    lb = 0,
    ub = 1,
    *,
    device = None,
):
    N = V.size(0)
    noise = torch.randn_like(V, device = device) * sigma + mu
    V.add_(noise)
    
    mask_cnt = int(V[0].numel() * mask_per)
    if mask_cnt > 0:
        flat_V = V.reshape(N, -1)
        idx = torch.rand(N, flat_V.size(1), device = device).topk(mask_cnt, dim = 1).indices
        rand_vals = torch.empty(N, mask_cnt, device = device).uniform_(lb, ub)

        flat_V.scatter_(1, idx, rand_vals)

    return V
