
import torch

r'''
generate a tensor with `N_memory` real tensors of size `size` and bounded by [lb, ub]
'''
def gen_continuous(
    N: int,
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
def gen_discrete(
    N: int,
    size: tuple,
    lb = 0,
    ub = 1,
    *,
    device = None,
):
    return torch.randint(lb, ub + 1, size = (N, *size), device = device)
    

def make_noisy_(
    V: torch.Tensor,
    mask: float,
    bias: float,
    noise: float,
    lb = 0,
    ub = 1,
    *,
    device = None,
):
    alpha = mask
    mu = bias * (ub - lb)
    sigma = noise * (ub - lb) / 2
    
    N, dim = V.shape
    bias_gen = torch.Generator(device = device)
    bias_gen.manual_seed(0)
    noise = torch.randint(-1, 2, (dim,), device = device) * mu + torch.randn_like(V, device = device) * sigma
    V.add_(noise)
    
    mask_cnt = int(V[0].numel() * alpha)
    if mask_cnt > 0:
        flat_V = V.reshape(N, -1)
        idx = torch.rand(N, flat_V.size(1), device = device).topk(mask_cnt, dim = 1).indices
        rand_vals = torch.empty(N, mask_cnt, device = device).uniform_(lb, ub)

        flat_V.scatter_(1, idx, rand_vals)

    return V

def make_noisy(
    V: torch.Tensor,
    mask_per: float,
    mu: float,
    sigma: float,
    lb = 0,
    ub = 1,
    *,
    device = None,
):
    return make_noisy_(V.clone(), mask_per, mu, sigma, lb, ub, device = device)


def make_tests(
    N: int,
    V: torch.Tensor,
    make_noisy_para: tuple,
    *,
    device = None,
):
    idx = torch.randint(0, V.size(0), size = (N,), device = device)
    return make_noisy_(V[idx], *make_noisy_para, device = device), idx
