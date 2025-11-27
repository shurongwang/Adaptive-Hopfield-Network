
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

class SpiderOld(nn.Module):

    def __init__(
        self,
        patterns: torch.Tensor,
        device,
        d1 = False,
        d2 = True,
    ):
        super().__init__()

        self.b = 4
        self.V = patterns.to(device)
        dim = patterns.size(1)
        self.W_dif = nn.Parameter(torch.zeros(dim // self.b, device = device))
        self.W_dot = nn.Parameter(torch.zeros(dim // self.b, device = device))
        self.device = device
        self.d1 = d1
        self.d2 = d2
        
    def score(
        self,
        X: torch.Tensor
    ):
        p = 2
        dif = pow(X[:, None, :] - self.V[None, :, :], p).sort(dim = 2, descending = self.d1)[0]
        dif_ftpt = torch.pow(torch.cumsum(dif, dim = 2), 1/p)[:, :, self.b - 1::self.b]

        dot = (X[:, None, :] * self.V[None, :, :]).sort(dim = 2, descending = self.d2)[0]
        dot_ftpt = torch.cumsum(dot, dim = 2)[:, :, self.b - 1::self.b]

        score = torch.softmax(dif_ftpt @ self.W_dif + dot_ftpt @ self.W_dot, dim = 1)
        return score

    def forward(
        self,
        X: torch.Tensor
    ):
        score = self.score(X)
        return score @ self.V

    def loss(
        self,
        X: torch.Tensor,
        Y: torch.Tensor
    ):
        Y_0 = self.score(X)
        return nn.MSELoss(reduction = 'mean')(Y_0, Y)

    def train(
        self,
        V: torch.Tensor,
        *,
        N_epoch: int,
        optimizer,
        learning_rate,
        fix_sample,
        N_sample,
        sampler,
        sample_para: tuple,
        tqdm,
    ):
        optim = optimizer(self.parameters(), lr = learning_rate)
        tqdm_bar = tqdm(range(N_epoch), colour = 'blue')
        U, idx = sampler(N_sample, V, sample_para, device = self.device)
        for epoch in tqdm_bar:
            optim.zero_grad()

            if not fix_sample:
                U, idx = sampler(N_sample, V, sample_para, device = self.device)
            L = self.loss(U, nn.functional.one_hot(idx, V.size(0)).float())
            L.backward()
            optim.step()

            tqdm_bar.set_postfix(loss = f'{L.item():.4f}')


class Spider(nn.Module):

    def __init__(
        self,
        patterns: torch.Tensor,
        device,
        U_mode = 'triu',
        U_learnable = True,
        loss_fn = 'MSELoss',
        flag = 0,
        b = 4,
        sort_enable = True,
        dot_enable = True,
        descend = (True, False)
    ):
        super().__init__()

        self.b = b
        self.V = patterns.to(device)
        # self.V = nn.Parameter(patterns.clone().to(device))
        dim = patterns.size(1)

        if U_mode == 'triu':
            self.U1 = torch.triu(torch.ones((dim, dim), device = device), diagonal = 0)
            self.U2 = torch.triu(torch.ones((dim, dim), device = device), diagonal = 0)
        elif U_mode == 'eye':
            self.U1 = torch.eye(dim, device = device)
            self.U2 = torch.eye(dim, device = device)
        elif U_mode == 'randn':
            self.U1 = torch.randn((dim, dim), device = device)
            self.U2 = torch.randn((dim, dim), device = device)

        if U_learnable:
            self.U1 = nn.Parameter(self.U1)
            self.U2 = nn.Parameter(self.U2)

        self.w_dis = nn.Parameter(torch.zeros(dim // self.b, device = device))
        self.w_dot = nn.Parameter(torch.zeros(dim // self.b, device = device))
        self.beta_dis = nn.Parameter(torch.ones(1, device = device))
        self.beta_dot = nn.Parameter(torch.ones(1, device = device))
        if flag == 1:
            self.w_dis = nn.Parameter(torch.randn(dim // self.b, device = device))
            self.w_dot = nn.Parameter(torch.randn(dim // self.b, device = device))
            self.beta_dis = nn.Parameter(torch.randn(1, device = device))
            self.beta_dot = nn.Parameter(torch.randn(1, device = device))

        self.loss_name = loss_fn
        if loss_fn == 'MSELoss':
            self.loss_fn = nn.MSELoss(reduction = 'sum')
        elif loss_fn == 'CrossEntropyLoss':
            self.loss_fn = nn.CrossEntropyLoss(label_smoothing = 0.1)
        elif loss_fn == 'NLLLoss':
            self.loss_fn = nn.NLLLoss()

        self.flag = flag
        self.sort_enable = sort_enable
        self.descend = descend
        self.dot_enable = dot_enable
        self.device = device
        
    def score(
        self,
        X: torch.Tensor
    ):
        p = 2
        if self.sort_enable:
            dis = (-pow(X[:, None, :] - self.V[None, :, :], p)).sort(dim = 2, descending = self.descend[0])[0]
        else:
            dis = (-pow(X[:, None, :] - self.V[None, :, :], p))
        ftpt_dis = (dis @ self.U1)[:, :, self.b - 1::self.b]
        score = self.beta_dis * ftpt_dis @ self.w_dis

        if self.dot_enable:
            if self.sort_enable:
                dot = (X[:, None, :] * self.V[None, :, :]).sort(dim = 2, descending = self.descend[1])[0]
            else:
                dot = (X[:, None, :] * self.V[None, :, :])
            ftpt_dot = (dot @ self.U2)[:, :, self.b - 1::self.b]
            score = score + self.beta_dot * ftpt_dot @ self.w_dot

        return score

    def score_w_id(
        self,
        X: torch.Tensor,
        V_id: torch.Tensor
    ):
        V = self.V[V_id]
        p = 2
        dis = (-pow(X - V, p)).sort(dim = 1, descending = self.descend[0])[0]
        ftpt_dis = (dis @ self.U1)[:, self.b - 1::self.b]

        dot = (X * V).sort(dim = 1, descending = self.descend[1])[0]
        ftpt_dot = (dot @ self.U2)[:, self.b - 1::self.b]

        score = self.beta_dis * ftpt_dis @ self.w_dis + self.beta_dot * ftpt_dot @ self.w_dot
        # score = torch.softmax(
        #     self.beta_dis * dis_ftpt @ self.W_dis +
        #     self.beta_dot * dot_ftpt @ self.W_dot,
        #     dim = 1
        # )
        return score

    def forward(
        self,
        X: torch.Tensor
    ):
        batch_size = 2000
        batches = torch.split(X, batch_size, dim = 0)
        batch_results = []
        for X_batch in batches:
            batch_results.append(self.score(X_batch))
        score = torch.cat(batch_results)
        # score = self.score(X)
        #
        score = torch.softmax(score, dim = 1)
        return score @ self.V

    def loss(
        self,
        X: torch.Tensor,
        Y: torch.Tensor
    ):
        if self.loss_name == 'NLLLoss':
            Y = torch.argmax(Y, dim = 1)
            Y_0 = self.score_w_id(X, Y)
            # print(Y_0)
            # exit(0)
            Y_0 = Y_0
            return torch.sum(Y_0, dim = 0)
        Y_0 = self.score(X)
        if self.loss_name == 'MSELoss':
            Y_0 = torch.softmax(Y_0, dim = 1)
        # return nn.MSELoss(reduction = 'sum')(Y_0, Y)
        # print(Y_0.shape, Y.shape)
        return self.loss_fn(Y_0, Y)

    def train(
        self,
        V: torch.Tensor,
        *,
        N_epoch: int,
        optimizer,
        learning_rate,
        fix_sample,
        N_sample,
        sampler,
        sample_para: tuple,
        tqdm,
    ):
        optim = optimizer(self.parameters(), lr = learning_rate)
        tqdm_bar = tqdm(range(N_epoch), colour = 'blue')
        U, idx = sampler(N_sample, V, sample_para, device = self.device)

        for epoch in tqdm_bar:
            optim.zero_grad()

            if not fix_sample:
                U, idx = sampler(N_sample, V, sample_para, device = self.device)

            L = self.loss(U, nn.functional.one_hot(idx, self.V.size(0)).float())
            L.backward()
            optim.step()

            tqdm_bar.set_postfix(loss = f'{L.item():.4f}')


class SpiderNew(nn.Module):

    def __init__(
        self,
        patterns: torch.Tensor,
        device,
        d1 = False,
        d2 = True,
    ):
        super().__init__()

        self.b = 4
        self.V = patterns.to(device)
        dim = patterns.size(1)
        self.W_dis = nn.Parameter(torch.zeros(dim // self.b, device = device))
        # self.W_dif = nn.Parameter(torch.zeros(dim // self.b, device = device))
        self.b_dif = nn.Parameter(torch.zeros(dim // self.b, device = device))
        self.W_dot = nn.Parameter(torch.zeros(dim // self.b, device = device))
        self.beta_dis = nn.Parameter(torch.ones(1, device = device))
        # self.beta_dif = nn.Parameter(torch.ones(1, device = device))
        self.beta_dot = nn.Parameter(torch.ones(1, device = device))
        # self.beta_dif = torch.ones(1, device = device)
        # self.beta_dot = torch.ones(1, device = device)
        self.device = device
        self.d1 = d1
        self.d2 = d2
        
    def score(
        self,
        X: torch.Tensor,
        dbg = 0
    ):
        p = 2
        dis = pow(X[:, None, :] - self.V[None, :, :], p).sort(dim = 2, descending = self.d1)[0]
        dis_ftpt = torch.pow(torch.cumsum(dis, dim = 2), 1/p)[:, :, self.b - 1::self.b]
        # dis_ftpt = torch.pow(dis, 1/p)[:, :, self.b - 1::self.b]

        # dif = (X[:, None, :] - self.V[None, :, :])#.sort(dim = 2, descending = self.d1)[0]
        # dif_ftpt = dif[:, :, self.b - 1::self.b]
        # dif_ftpt = 1 - (dif[:, :, self.b - 1::self.b] + self.b_dif).square()
        # dif_ftpt = 1 - (dif[:, :, self.b - 1::self.b] + self.b_dif).square()

        dot = (X[:, None, :] * self.V[None, :, :]).sort(dim = 2, descending = self.d2)[0]
        dot_ftpt = torch.cumsum(dot, dim = 2)[:, :, self.b - 1::self.b]
        # dot = (X[:, None, :] * self.V[None, :, :]).sort(dim = 2, descending = self.d2)[0]
        # dot_ftpt = dot[:, :, self.b - 1::self.b]

        # ln = nn.LayerNorm(dif_ftpt.shape, device = self.device)
        # dif_ftpt = ln(dif_ftpt)
        # dot_ftpt = ln(dot_ftpt)

        score = torch.softmax(
            self.beta_dis * dis_ftpt @ self.W_dis +
            # self.beta_dif * dif_ftpt @ self.W_dif +
            self.beta_dot * dot_ftpt @ self.W_dot +
            0,
            dim = 1
        )
        return score

    def forward(
        self,
        X: torch.Tensor
    ):
        batch_size = 100
        batches = torch.split(X, batch_size, dim = 0)
        batch_results = []
        for X_batch in batches:
            batch_results.append(self.score(X_batch))
        score = torch.cat(batch_results)
        # score = self.score(X)
        return score @ self.V

    def loss(
        self,
        X: torch.Tensor,
        Y: torch.Tensor
    ):
        Y_0 = self.score(X)
        return nn.MSELoss(reduction = 'sum')(Y_0, Y)

    def train(
        self,
        V: torch.Tensor,
        *,
        N_epoch: int,
        optimizer,
        learning_rate,
        fix_sample,
        N_sample,
        sampler,
        sample_para: tuple,
        tqdm,
    ):
        optim = optimizer(self.parameters(), lr = learning_rate)
        tqdm_bar = tqdm(range(N_epoch), colour = 'blue')
        U, idx = sampler(N_sample, V, sample_para, device = self.device)
        for epoch in tqdm_bar:
            optim.zero_grad()

            if not fix_sample:
                U, idx = sampler(N_sample, V, sample_para, device = self.device)
            L = self.loss(U, nn.functional.one_hot(idx, V.size(0)).float())
            L.backward()
            optim.step()

            tqdm_bar.set_postfix(loss = f'{L.item():.4f}')


# class SpiderNew(nn.Module):

#     def __init__(
#         self,
#         patterns: torch.Tensor,
#         device,
#         d1 = False,
#         d2 = True,
#     ):
#         super().__init__()

#         self.b = 4
#         self.V = patterns.to(device)
#         dim = patterns.size(1)
#         self.W_dif = nn.Parameter(torch.zeros(dim // self.b, device = device))
#         self.W_dot = nn.Parameter(torch.zeros(dim // self.b, device = device))
#         self.beta_dif = nn.Parameter(torch.ones(1, device = device))
#         self.beta_dot = nn.Parameter(torch.ones(1, device = device))
#         # self.beta_dif = torch.ones(1, device = device)
#         # self.beta_dot = torch.ones(1, device = device)
#         self.device = device
#         self.d1 = d1
#         self.d2 = d2
        
#     def score(
#         self,
#         X: torch.Tensor
#     ):
#         p = 2
#         dif = pow(X[:, None, :] - self.V[None, :, :], p).sort(dim = 2, descending = self.d1)[0]
#         dif_ftpt = torch.pow(torch.cumsum(dif, dim = 2), 1/p)[:, :, self.b - 1::self.b]

#         dot = (X[:, None, :] * self.V[None, :, :]).sort(dim = 2, descending = self.d2)[0]
#         dot_ftpt = torch.cumsum(dot, dim = 2)[:, :, self.b - 1::self.b]

#         ln = nn.LayerNorm(dif_ftpt.shape, device = self.device)
#         dif_ftpt = ln(dif_ftpt)
#         dot_ftpt = ln(dot_ftpt)

        
#         score = self.beta_dif * dif_ftpt @ self.W_dif + self.beta_dot * dot_ftpt @ self.W_dot
#         # ln = nn.LayerNorm(score.shape, device = self.device)
#         # score = ln(score)
#         score = torch.softmax(score, dim = 1)
#         return score

#     def forward(
#         self,
#         X: torch.Tensor
#     ):
#         score = self.score(X)
#         return score @ self.V

#     def loss(
#         self,
#         X: torch.Tensor,
#         Y: torch.Tensor
#     ):
#         Y_0 = self.score(X)
#         return nn.MSELoss(reduction = 'sum')(Y_0, Y)

#     def train(
#         self,
#         V: torch.Tensor,
#         *,
#         N_epoch: int,
#         optimizer,
#         learning_rate,
#         fix_sample,
#         N_sample,
#         sampler,
#         sample_para: tuple,
#         tqdm,
#     ):
#         optim = optimizer(self.parameters(), lr = learning_rate)
#         tqdm_bar = tqdm(range(N_epoch), colour = 'blue')
#         U, idx = sampler(N_sample, V, sample_para, device = self.device)
#         for epoch in tqdm_bar:
#             optim.zero_grad()

#             if not fix_sample:
#                 U, idx = sampler(N_sample, V, sample_para, device = self.device)
#             L = self.loss(U, nn.functional.one_hot(idx, V.size(0)).float())
#             L.backward()
#             optim.step()

#             tqdm_bar.set_postfix(loss = f'{L.item():.4f}')

            
class SpiderClassifier(nn.Module):

    def __init__(
        self,
        N_memory: int,
        dim: int,
        # patterns: torch.Tensor,
        C: int,
        d: int,
        d1: int,
        d2: int,
        device
    ):
        super().__init__()

        self.N_memory = N_memory
        self.dim = dim
        self.b = dim // d
        self.C = C
        len = dim // self.b
        last_hot = torch.zeros(len, device = device)
        last_hot[-1] = 1
        # self.WW = nn.Parameter(torch.triu(torch.ones(dim, dim, device = device), diagonal = 0))
        self.WW = nn.Parameter(torch.eye(dim, device = device))
        self.W_dif = nn.Parameter(last_hot)
        self.beta_dif = nn.Parameter(torch.ones((1,), device = device))
        last_hot2 = torch.zeros(len, device = device)
        last_hot2[-1] = 1
        self.W_dot = nn.Parameter(last_hot2)
        self.beta_dot = nn.Parameter(torch.ones((1,), device = device))
        self.W = nn.Linear(N_memory, C, device = device)

        triu = torch.triu(torch.ones(dim, dim, device = device), diagonal = 0)
        self.register_buffer('W1', triu)
        # self.W1 = nn.Parameter(torch.triu(torch.ones(dim, dim, device = device), diagonal = 0))
        # self.W1 = nn.Linear(d * N_memory, C, device = device)
        # self.W2 = nn.Linear(d * N_memory, C, device = device)
        self.device = device

        # self.kernel = nn.Parameter()
        self.kern = nn.Parameter(torch.eye(dim, device = device))

        self.d1 = d1
        self.d2 = d2
        
    def score(
        self,
        X: torch.Tensor
    ):

        # print(self.kern.grad)
        X = X# @ self.kern
        V = self.V# @ self.kern
        p = 2
        dif = pow(X[:, None, :] - V[None, :, :], p).sort(dim = 2, descending = self.d1)[0]
        # dif_ftpt = torch.pow(torch.clamp(dif @ self.WW, 1e-4), 1/p)[:, :, self.b - 1::self.b]
        # dif_ftpt = torch.pow(torch.clamp(torch.cumsum(dif, dim = 2), 1e-4), 1/p)[:, :, self.b - 1::self.b]
        # dif_ftpt = dif[:, :, self.b - 1::self.b]

        dif_ftpt = (dif @ self.W1)[:, :, self.b - 1::self.b].clamp(1e-4).pow(1/p)

        # dot = (X[:, None, :] * V[None, :, :]).sort(dim = 2, descending = self.d2)[0]
        # dot_ftpt = torch.cumsum(dot, dim = 2)[:, :, self.b - 1::self.b]

        score = self.beta_dif * dif_ftpt @ self.W_dif# + self.beta_dot * dot_ftpt @ self.W_dot
        # score = self.beta_dot * dot_ftpt @ self.W_dot
        normalizer = nn.LayerNorm(score.shape, device = self.device)
        # normalizer = RMSNorm(score.shape, device = self.device)
        score = normalizer(score)
        # score = torch.nn.functional.sigmoid(score)
        # score = torch.softmax(score, dim = 1)

        score = torch.softmax(self.W(score), dim = 1)

        return score

    def forward(
        self,
        X: torch.Tensor
    ):
        score = self.score(X)
        return score @ self.V

    def loss(
        self,
        X: torch.Tensor,
        Y: torch.Tensor
    ):
        Y_0 = self.score(X)
        return nn.MSELoss(reduction = 'sum')(Y_0, Y)

    def train(
        self,
        X_train: torch.Tensor,
        Y_train: torch.Tensor,
        X_test: torch.Tensor,
        Y_test: torch.Tensor,
        *,
        N_epoch: int,
        batch_size: int,
        optimizer,
        learning_rate: float,
        sched_name: str,
        tqdm,
        test_period = 50,
        test_batch_size = 2000,
    ):

        dataset = TensorDataset(X_train, Y_train)
        dataloader = DataLoader(dataset, batch_size = batch_size, shuffle = True)
        tqdm_bar = tqdm(range(N_epoch), colour = 'blue')
        results = []
        iters = len(dataloader)

        optim = optimizer(self.parameters(), lr = learning_rate)
        # sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max = N_epoch, eta_min = 0)
        if sched_name == 'warm':
            sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optim, T_0 = 50, eta_min = 0)
        elif sched_name == 'plateau':
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode = 'min', factor = 0.5, patience = 5)
        # sched = torch.optim.lr_scheduler.OneCycleLR(optim, max_lr = 1e-2, steps_per_epoch = iters, epochs = N_epoch)

        for epoch in tqdm_bar:
        # for epoch in range(N_epoch):
            L = 0.
            i = 0
            for X_batch, Y_batch in dataloader:
                optim.zero_grad()
                loss = self.loss(X_batch, Y_batch)
                loss.backward()
                # torch.nn.utils.clip_grad_value_(self.parameters(), 1.0)
                optim.step()
                L += loss
                i += 1
                if sched_name == 'warm':
                    sched.step(epoch + i / iters)
                # sched.step()
            if sched_name == 'plateau':
                sched.step(L)
            tqdm_bar.set_postfix(loss = f'{L.item():.4f}')

            if (epoch + 1) % test_period == 0:
                res = self.test(X_test, Y_test, test_batch_size)
                results.append(res)
                tqdm_bar.write(f'{res:.4f}')

        print('done')
        return torch.Tensor(results)

    def test(
        self,
        X_test: torch.Tensor,
        Y_test: torch.Tensor,
        batch_size = 2000,
    ):
        dataset = TensorDataset(X_test, Y_test)
        dataloader = DataLoader(dataset, batch_size = batch_size, shuffle = False)
        res = 0.
        for X_batch, Y_batch in dataloader:
            Y_model = self.score(X_batch)
            correct = Y_model.argmax(dim = 1) == Y_batch.argmax(dim = 1)
            res += correct.sum()
        res /= Y_test.size(0)
        return res

    def store(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        picker,
    ):
        X_neg = X[torch.where(Y[:, 0] == 1)[0]]
        X_pos = X[torch.where(Y[:, 1] == 1)[0]]

        N_neg = self.N_memory // 2
        N_pos = self.N_memory - N_neg

        self.V = torch.concat((picker(X_neg, N_neg), picker(X_pos, N_pos)))
        self.V = nn.Parameter(self.V)
        return self.V

class RMSNorm(nn.Module):
    def __init__(self, dim, device, eps=1e-6):
        """
        Root Mean Square Layer Normalization

        Args:
            dim: The dimension of the input (last dimension)
            eps: Small epsilon for numerical stability
        """
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, device = device))
        self.device = device

    def _norm(self, x):
        """Compute the RMS normalization"""
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (..., dim)
        Returns:
            Normalized tensor of same shape
        """
        output = self._norm(x.float()).type_as(x)
        return output * self.weight

