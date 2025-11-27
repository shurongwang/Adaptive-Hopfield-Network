
from tqdm.auto import tqdm
import torch

def train(model,
          X: torch.Tensor,
          Y: torch.Tensor,
          N_epoch: int,
          optim):

    tqdm_bar = tqdm(range(N_epoch), colour = 'blue')
    for epoch in tqdm_bar:
        optim.zero_grad()

        L = model.loss(X, Y)
        L.backward()
        optim.step()

        tqdm_bar.set_postfix(loss = f'{L.item():.4f}')
