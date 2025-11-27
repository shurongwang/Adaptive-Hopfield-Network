
import torch
import torch.nn as nn
from spider8 import Spider
from hopfield import KernelizedHopfield
import test
from tqdm.auto import tqdm

import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--gpu', type = int, default = 1)
parser.add_argument('--pattern', type = int, default = 1024)
args = parser.parse_args()

cuda = torch.device(f'cuda:{args.gpu}')

N_modal = 3
N_pattern = args.pattern
dim = 32
hidden_dim = 16
N_test = 1000

def randu(size, device = None):
    return torch.rand(size = size, device = device) * 2 - 1

# patterns (N_modal, N_pattern, dim)
# stores the original patterns
patterns = randu(size = (N_modal, N_pattern, dim), device = cuda)

# encoders (N_modal, dim, hidden_dim)
# a linear map that encodes pattern to hidden states
encoders = randu(size = (N_modal, dim, hidden_dim), device = cuda)

# hidden_states (N_modal, N_pattern, hidden_dim)
# hidden state for all patterns
hidden_states = torch.einsum('mpd,mdh->mph', patterns, encoders)

# multimodal_patterns (N_pattern, N_modal * hidden_dim)
# A vector representation of concatenation of a pattern across different modals
multimodal_patterns = hidden_states.transpose(0, 1).reshape(N_pattern, N_modal * hidden_dim)

# key_patterns (N_modal * N_pattern, hidden_dim + dim)
# store the hidden state and the original pattern so that one can revert
# the original pattern from hidden state
key_patterns = torch.cat((hidden_states, patterns), dim = 2).view(-1, hidden_dim + dim)

def make_test(N_test, device = None, Y_test = None):
    if Y_test is None:
        Y_test = torch.randint(0, N_pattern, size = (N_test,), device = device) 
    modal_id = torch.randint(0, N_modal, size = (N_test,), device = device)

    sigma = 0.2
    X_test = hidden_states[modal_id, Y_test] + torch.randn(size = (N_test, hidden_dim), device = device) * sigma
    return X_test, Y_test

def make_sample_1(N_sample, patterns, para, device = None):
    N_modal, N_pattern, _ = patterns.shape
    idx = torch.randint(0, N_pattern, size = (N_sample,), device = device) 
    modal_id = torch.randint(0, N_modal, size = (N_sample,), device = device)

    X = patterns[modal_id, idx].repeat(1, N_modal)
    sigma = 0.2
    X += torch.randn(size = X.shape, device = device) * sigma
    return X, idx

def make_sample_2(N_sample, patterns, para, device = None, Y_test = None):
    N_pattern, _ = patterns.shape
    hidden_dim, dim = para
    idx = torch.randint(0, N_pattern, size = (N_sample,), device = device) 
    X = randu(size = (N_sample, hidden_dim + dim), device = device)
    X[:, 0:hidden_dim] = patterns[idx, 0:hidden_dim]

    return X, idx

def eval(model_1, model_2, X_test, Y_test):
    N_test = X_test.size(0)

    # (N_test, N_modal * hidden_dim)
    X_1 = torch.zeros(size = (N_test, N_modal * hidden_dim), device = model_1.device)
    X_1 = X_test.repeat(1, N_modal)

    # (N_test, N_modal * hidden_dim)
    Y_1 = model_1(X_1)
    # (N_test * N_modal, hidden_dim)
    Y_1 = Y_1.reshape(N_test * N_modal, hidden_dim)

    # (N_test * N_modal, hidden_dim + dim)
    X_2 = randu(size = (N_test * N_modal, hidden_dim + dim), device = model_2.device)
    X_2[:, 0:hidden_dim] = Y_1

    # (N_test * N_modal, hidden_dim + dim)
    Y_2 = model_2(X_2)
    Y_2 = test.find_match(patterns.view(-1, dim), Y_2[:, hidden_dim:], nn.MSELoss) % N_pattern
    count = ((Y_2.view(N_test, N_modal) == Y_test.unsqueeze(1)).all(dim = 1)).sum()

    return count / N_test


N_test = 1000
X_test, Y_test = make_test(N_test, device = cuda)

m_hop_1 = KernelizedHopfield(multimodal_patterns, cuda)
m_hop_2 = KernelizedHopfield(key_patterns, cuda)
k_hop_1 = KernelizedHopfield(multimodal_patterns, cuda)
k_hop_2 = KernelizedHopfield(key_patterns, cuda)
k_hop_1.train(
    hidden_states,
    N_epoch = 2000,
    optimizer = torch.optim.AdamW,
    learning_rate = 0.001,
    fix_sample = False,
    N_sample = 256,
    sampler = make_sample_1,
    sample_para = (),
    tqdm = tqdm
)
k_hop_2.train(
    key_patterns,
    N_epoch = 2000,
    optimizer = torch.optim.AdamW,
    learning_rate = 0.0001,
    fix_sample = False,
    N_sample = 256,
    sampler = make_sample_2,
    sample_para = (hidden_dim, dim),
    tqdm = tqdm
)

a_hop_1 = Spider(multimodal_patterns, cuda, b = 1)
a_hop_2 = Spider(key_patterns, cuda, b = 1)
a_hop_1.train(
    hidden_states,
    N_epoch = 100,
    optimizer = torch.optim.AdamW,
    learning_rate = 0.01,
    fix_sample = False,
    N_sample = 256,
    sampler = make_sample_1,
    sample_para = (),
    tqdm = tqdm
)
a_hop_2.train(
    key_patterns,
    N_epoch = 100,
    optimizer = torch.optim.AdamW,
    learning_rate = 0.01,
    fix_sample = False,
    N_sample = 256,
    sampler = make_sample_2,
    sample_para = (hidden_dim, dim),
    tqdm = tqdm
)

print('Accuracy (%)')
print(f'M-Hop + M-Hop: {eval(m_hop_1, m_hop_2, X_test, Y_test):.4f}')
print(f'K-Hop + K-Hop: {eval(k_hop_1, k_hop_2, X_test, Y_test):.4f}')
print(f'K-Hop + A-Hop: {eval(k_hop_1, a_hop_2, X_test, Y_test):.4f}')
print(f'A-Hop + K-Hop: {eval(a_hop_1, k_hop_2, X_test, Y_test):.4f}')
print(f'A-Hop + A-Hop: {eval(a_hop_1, a_hop_2, X_test, Y_test):.4f}')
