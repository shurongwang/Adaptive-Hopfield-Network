
import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import data as memory
import test as test
import train as train

import utils
from utils import red, green, blue
from tqdm.auto import tqdm

from spider8 import SpiderOld, Spider, SpiderNew, SpiderClassifier
from hopfield import UniformHopfield, KernelizedHopfield,KernelizedHopfieldClassifier, MLP

parser = argparse.ArgumentParser()
parser.add_argument('--gpu', type = int, default = 0)
parser.add_argument('--dataset', type = str, default = None)
parser.add_argument('--epoch', type = int, default = 250)
parser.add_argument('--lr', type = float, default = 1e-3)
parser.add_argument('--batch_size', type = int, default = 500)
parser.add_argument('--memory', type = int, default = 100)
parser.add_argument('--model', type = str, default = 'spider')
parser.add_argument('--scheduler', type = str, default = 'warm')
parser.add_argument('--cluster', type = int, default = 0)
parser.add_argument('--mnist', type = int, default = 0)
parser.add_argument('--dim', type = int, default = 64)

args = parser.parse_args()

seed = 2
# torch.manual_seed(seed)
cuda = torch.device(f'cuda:{args.gpu}')

model_dict = {
    'spider': SpiderClassifier,
    'kernel': KernelizedHopfieldClassifier,
}

def print_conf(conf, N_spider = 8):
    i = 0
    for C in conf:
        j = 0
        for c in C:
            if j // N_spider == i:
                print(red(f'{c:.2f}'), end = ' ')
            else:
                print(f'{c:.2f}', end = ' ')
            j += 1
        print()
        i += 1
    print()

# dim = 64
# args.dim = dim
N_memory = args.memory
N_test = 1000
N_epoch = args.epoch
alpha, mean, std = 0.6, 0.6, 0.
lb, rb = -1., 1.

def test_a_lot(
    X_train: torch.Tensor,
    Y_train: torch.Tensor,
    X_test: torch.Tensor,
    Y_test: torch.Tensor,
    args,
    N_test = 5,
):
    results = []
    for t in range(N_test):
        prototype = model_dict[args.model]
        if prototype == SpiderClassifier:
            model = prototype(args.memory, args.dim, 2, X_train.size(1), False, True, cuda)
        else:
            model = prototype(args.memory, args.dim, 2, cuda)

        if args.cluster:
            picker = utils.k_means_clustering
        else:
            picker = utils.random_picker

        model.store(X_train, Y_train, picker)
        # print(V.shape)
    
        res = model.train(
            X_train, Y_train,
            X_test, Y_test,
            N_epoch = args.epoch,
            batch_size = args.batch_size,
            optimizer = torch.optim.AdamW,
            learning_rate = args.lr,
            sched_name = args.scheduler,
            tqdm = tqdm,
        )
        results.append(res)

    results = torch.stack(results, dim = 0)
    mean = results.mean(dim = 0)
    std = results.std(dim = 0)
    return mean, std

def memorize_chart(
    N_trials = 5,
):
    tests = [
        # (0.3, 0.3, 0.3),
        # (0.2, 0.05, 0.0),
        (0.4, 0.4, 0.4),
        (0.5, 0.5, 0.5),
        # (0.9, 0.0, 0.0),
        # (0.6, 0.6, 0.6),
        # (0.7, 0.7, 0.7),
        # (0.8, 0.8, 0.8),
        # (0.85, 0.85, 0.85),
        # (0.95, 0.0, 0.0),
        # (0.95, 0.95, 0.95),
        # (1.0, 1.0, 1.0)

        # (0.8, 0.0, 0.0),
        # (0.6, 0.0, 0.3),
        # (0.5, 0.0, 0.5),
        # (0.3, 0.0, 0.6),
        # (0.0, 0.0, 0.8),
        # (0.0, 0.3, 0.6),
        # (0.0, 0.5, 0.5),
        # (0.0, 0.6, 0.3),
        # (0.0, 0.8, 0.0),
        # (0.3, 0.6, 0.0),
        # (0.5, 0.5, 0.0),
        # (0.6, 0.3, 0.0),
    ]

    AC = torch.zeros((100, len(tests), N_trials))
    MS = torch.zeros((100, len(tests), N_trials))

    MNIST = args.mnist
    
    X_train = torch.load('./MNIST/X_train.pt').to(cuda) * (rb - lb) + lb
    Y_train = torch.load('./MNIST/Y_train.pt').to(cuda)
    X_test = torch.load('./MNIST/X_test.pt').to(cuda) * (rb - lb) + lb
    Y_test = torch.load('./MNIST/Y_test.pt').to(cuda)


    for test_id in range(N_trials):

        setting = -1
        for (alpha, mean, std) in tests:
            if MNIST:
                ids = torch.arange(N_memory)
                ids = torch.randperm(X_train.size(0))[0:N_memory]
                V = X_train[ids, :]
                dim = V.size(1)
            else:
                dim = args.dim
                V = memory.gen_continuous(N_memory, (dim,), lb, rb, device = cuda)
            print(f'mask {alpha}, bias {mean}, noise {std}')
            U, idx = memory.make_tests(N_test, V, (alpha, mean, std, lb, rb), device = cuda)
            setting += 1
            models = []

            # for i in range(10):
            #     utils.print_mnist_ansi(U[i] - V[idx[i]])
            # utils.print_mnist_ansi(U[0])
            # utils.print_mnist_ansi(V[idx[0]])

            # print((U - V[idx])[0])
    
            # model1 = Spider(V, cuda, False, False)
            # model1.train(
            #     V,
            #     N_epoch = 200,
            #     optimizer = torch.optim.Adam,
            #     learning_rate = 0.1,
            #     fix_sample = False,
            #     N_sample = 256,
            #     sampler = memory.make_tests,
            #     sample_para = (alpha, mean, std, lb, rb),
            #     tqdm = tqdm
            # )
            # models.append(model1)

            model1 = Spider(V, cuda, 'triu', False, 'MSELoss', b = 4, flag = 0)
            model1.train(
                V,
                N_epoch = 200,
                optimizer = torch.optim.AdamW,
                learning_rate = 0.1,
                fix_sample = False,
                N_sample = 256,
                sampler = memory.make_tests,
                sample_para = (alpha, mean, std, lb, rb),
                tqdm = tqdm
            )
            models.append(model1)

            # print(model1.w_dis)

            model2 = Spider(V, cuda, 'randn', False, 'MSELoss', b = 4, flag = 0)
            model2.train(
                V,
                N_epoch = 200,
                optimizer = torch.optim.AdamW,
                learning_rate = 0.1,
                fix_sample = False,
                N_sample = 256,
                sampler = memory.make_tests,
                sample_para = (alpha, mean, std, lb, rb),
                tqdm = tqdm
            )
            models.append(model2)

            # print(model2.w_dis)

            # model1 = Spider(V, cuda, 'eye', False)
            # model1.train(
            #     V,
            #     N_epoch = 200,
            #     optimizer = torch.optim.Adam,
            #     learning_rate = 0.1,
            #     fix_sample = False,
            #     N_sample = 256,
            #     sampler = memory.make_tests,
            #     sample_para = (alpha, mean, std, lb, rb),
            #     tqdm = tqdm
            # )
            # models.append(model1)

            # model2 = SpiderNew(V, cuda, False, False)
            # model2.train(
            #     V,
            #     N_epoch = 200,
            #     optimizer = torch.optim.Adam,
            #     learning_rate = 0.1, # 0.1 for 64 dim random memory, 0.01 for MNIST
            #     fix_sample = False,
            #     N_sample = 256,
            #     sampler = memory.make_tests,
            #     sample_para = (alpha, mean, std, lb, rb),
            #     tqdm = tqdm
            # )
            # models.append(model2)

            # model2.score(U[0:8], 1)

            # print(model2.b_dif)

            # model2 = UniformHopfield(V, cuda)
            # model2.train(
            #     V,
            #     N_epoch = 200,
            #     optimizer = torch.optim.SGD,
            #     learning_rate = 0.01,
            #     tqdm = tqdm
            # )
            # models.append(model2)

            # model3 = KernelizedHopfield(V, cuda)
            # model3.train(
            #     V,
            #     N_epoch = 500,
            #     optimizer = torch.optim.Adam,
            #     learning_rate = 0.00001,
            #     fix_sample = False,
            #     N_sample = 256,
            #     sampler = memory.make_tests,
            #     sample_para = (alpha, mean, std, lb, rb),
            #     tqdm = tqdm
            # )
            # models.append(model3)

            # model4 = KernelizedHopfield(V, cuda)
            # model4.train(
            #     V,
            #     N_epoch = 2000,
            #     optimizer = torch.optim.Adam,
            #     learning_rate = 0.0001,
            #     fix_sample = False,
            #     N_sample = 256,
            #     sampler = memory.make_tests,
            #     sample_para = (alpha, mean, std, lb, rb),
            #     tqdm = tqdm
            # )
            # models.append(model4)

            # model5 = MLP(V, cuda)
            # model5.train(
            #     V,
            #     N_epoch = 5000,
            #     optimizer = torch.optim.Adam,
            #     learning_rate = 0.001,
            #     fix_sample = False,
            #     N_sample = 256,
            #     sampler = memory.make_tests,
            #     sample_para = (alpha, mean, std, lb, rb),
            #     tqdm = tqdm
            # )
            # models.append(model5)

            model_id = 0
            for model in models:
                W = model(U)

                acc, mse = test.statistics(V, W, idx, test.find_match(V, W, nn.MSELoss))
                AC[model_id, setting, test_id] = acc
                MS[model_id, setting, test_id] = mse
                model_id += 1
                print(green(f'{acc:.4f}\t{mse:.4f}'))

            print()
    
            # ids = test.find_match(V, U, nn.MSELoss)
            # acc, mse = test.statistics(V, V[ids], idx, ids)
            # AC[model_id, setting, test_id] = acc
            # MS[model_id, setting, test_id] = mse
            # model_id += 1
            # print(f'{acc:.4f}\t{mse:.4f}')

            ids = test.find_match(V, U, nn.L1Loss)
            acc, mse = test.statistics(V, V[ids], idx, ids)
            AC[model_id, setting, test_id] = acc
            MS[model_id, setting, test_id] = mse
            model_id += 1
            print(f'{acc:.4f}\t{mse:.4f}')

            W = torch.softmax(U @ V.T, dim = 1) @ V
            acc, mse = test.statistics(V, W, idx, test.find_match(V, W, nn.MSELoss))
            AC[model_id, setting, test_id] = acc
            MS[model_id, setting, test_id] = mse
            model_id += 1
            print(f'{acc:.4f}\t{mse:.4f}')

    R11 = AC.mean(dim = 2)
    R12 = AC.std(dim = 2)
    R21 = MS.mean(dim = 2)
    R22 = MS.std(dim = 2)

    name = ['A-Hop', 'K-Hop', 'K2-Hop', 'U-Hop', 'M-Hop']

    for id in range(model_id):
        print(name[id])
        print(R11[id], R12[id])
        print(R21[id], R22[id])
        print()

if __name__ == '__main__':
    # folder = args.dataset
    # X_train = torch.load(f'./{folder}/X_train.pt').to(cuda) * (rb - lb) + lb
    # Y_train = torch.load(f'./{folder}/Y_train.pt').to(cuda)
    # X_test = torch.load(f'./{folder}/X_test.pt').to(cuda) * (rb - lb) + lb
    # Y_test = torch.load(f'./{folder}/Y_test.pt').to(cuda)

    # print(X_train.shape)
    # print(X_test.shape)
    # dim = X_train.size(1)
    # args.dim = X_train.size(1)

    # mean, std = test_a_lot(X_train, Y_train, X_test, Y_test, args)
    # print(mean, std)

    # exit(0)
    # print(Y_train[0:500].sum())
    # print(Y_test[:, 1].sum() / Y_test.size(0))

    # cluster = args.cluster
    # neg_pos = torch.where(Y_train[:, 0] == 1)[0]
    # pos_pos = torch.where(Y_train[:, 1] == 1)[0]

    # if cluster:
    #     X_neg = X_train[neg_pos]
    #     X_pos = X_train[pos_pos]

    #     neg_centers = utils.k_means_clustering(X_neg, N_memory)
    #     pos_centers = utils.k_means_clustering(X_pos, N_memory)
    #     V = torch.concat((neg_centers, pos_centers))
    # else:
    #     neg_pos = neg_pos[torch.randperm(neg_pos.size(0))]
    #     pos_pos = pos_pos[torch.randperm(pos_pos.size(0))]
    #     ids = torch.concat((neg_pos[:N_memory], pos_pos[:N_memory]))
    #     # ids = torch.arange(2 * N_memory)
    #     print(ids)
    
    #     V = X_train[ids, :]

    # # print(V)
    # # print(V.shape)
    # dim = V.size(1)

    # prototype = model_dict[args.model]
    # if prototype == SpiderClassifier:
    #     model = prototype(N_memory, dim, 2, 13, False, True, cuda)
    # else:
    #     model = prototype(N_memory, dim, 2, cuda)

    # if args.cluster:
    #     picker = utils.k_means_clustering
    # else:
    #     picker = utils.random_picker

    # V = model.store(X_train, Y_train, picker)
    # # print(V.shape)
    
    # res = model.train(
    #     X_train, Y_train,
    #     X_test, Y_test,
    #     N_epoch = args.epoch,
    #     batch_size = args.batch_size,
    #     optimizer = torch.optim.Adam,
    #     learning_rate = args.lr,
    #     tqdm = tqdm,
    # )
    # print(res)
    # exit(0)
    
    # # model = prototype()
    # # print(dim // model.b)
    # # model = KernelizedHopfield(V, 2, cuda)
    # # model.train(
    # #     X_train[0:2000], Y_train[0:2000],
    # #     N_epoch = 500,
    # #     optimizer = torch.optim.Adam,
    # #     learning_rate = 0.001,
    # #     tqdm = tqdm
    # # )
    # # X_train = X_train[0:20000]
    # # Y_train = Y_train[0:20000]
    # dataset = TensorDataset(X_train, Y_train)
    # dataloader = DataLoader(dataset, batch_size = args.batch_size, shuffle = True)
    # # model.b = 28 * 28 // 1
    # N_epoch = 250
    # # optim = torch.optim.Adam([
    # #     {'params': model.W_dif, 'lr': 1e-3},
    # #     # {'params': model.beta_dif, 'lr': 1e-3},
    # #     {'params': model.W_dot, 'lr': 1e-3},
    # #     # {'params': model.beta_dot, 'lr': 1e-3},
    # #     {'params': model.W.parameters(), 'lr': 1e-3},
    # #     # {'params': model.W1.parameters(), 'lr': 2e-3},
    # #     # {'params': model.W2.parameters(), 'lr': 2e-3}
    # # ])
    # optim = torch.optim.Adam(model.parameters(), lr = args.lr)
    # # sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max = N_epoch, eta_min = 0)
    # tqdm_bar = tqdm(range(N_epoch), colour = 'blue')
    # # U, idx = sampler(N_sample, V, sample_para, device = self.device)

    # for epoch in tqdm_bar:

    #     total_loss = 0.
    #     for X_batch, Y_batch in dataloader:
    #         optim.zero_grad()

    #         # if not fix_sample:
    #         #     U, idx = sampler(N_sample, V, sample_para, device = self.device)
    #         L = model.loss(X_batch, Y_batch)
    #         # L.retain_grad()
    #         L.backward()

    #         # exit(0)

    #         optim.step()
    #         # sched.step()
    #         total_loss += L

    #     tqdm_bar.set_postfix(loss = f'{total_loss.item():.4f}')
    #     if epoch % 10 == 9:
    #         Y_ = model.score(X_test[0:2000])
    #         tqdm_bar.write(f'{(torch.sum(torch.argmax(Y_, dim = 1) == torch.argmax(Y_test[0:2000], dim = 1)) / Y_.size(0)).item():.4f}')

    #     if epoch % 50 == 49:
    #         tqdm_bar.write(blue(f'{test.test(X_test, Y_test, model, 2000):.4f}'))
    #         # tqdm_bar.write(red(f'{test.test(X_train, Y_train, model, 2000):.4f}'))


    # print(test.test(X_test, Y_test, model, 2000))

    # # print(model.W_dif)
    # # print(model.W_dot)


    # exit(0)
    # # V = memory.gen_continuous(N_memory, (dim,), lb, rb, device = cuda)
    # X_train = torch.load('./MNIST/X_train.pt').to(cuda) * (rb - lb) + lb
    # Y_train = torch.load('./MNIST/Y_train.pt').to(cuda)
    # X_test = torch.load('./MNIST/X_test.pt').to(cuda) * (rb - lb) + lb
    # Y_test = torch.load('./MNIST/Y_test.pt').to(cuda)

    # # ids = torch.randperm(X_train.size(0))[0:N_memory]
    # ids = torch.arange(N_memory)
    # V = X_train[ids, :]
    # dim = V.size(1)

    # model = SpiderClassifier(V, 10, 7, cuda)
    # print(dim // model.b)
    # # model.train(
    # #     X_train[0:2000], Y_train[0:2000],
    # #     N_epoch = 500,
    # #     optimizer = torch.optim.Adam,
    # #     learning_rate = 0.001,
    # #     tqdm = tqdm
    # # )
    # X_train = X_train[0:20000]
    # Y_train = Y_train[0:20000]
    # dataset = TensorDataset(X_train, Y_train)
    # dataloader = DataLoader(dataset, batch_size = 200, shuffle = True)
    # # model.b = 28 * 28 // 1
    # N_epoch = 250
    # optim = torch.optim.Adam([
    #     {'params': model.W_dif, 'lr': 1e-3},
    #     # {'params': model.beta_dif, 'lr': 1e-3},
    #     {'params': model.W_dot, 'lr': 1e-3},
    #     # {'params': model.beta_dot, 'lr': 1e-3},
    #     {'params': model.W.parameters(), 'lr': 1e-3},
    #     # {'params': model.W1.parameters(), 'lr': 2e-3},
    #     # {'params': model.W2.parameters(), 'lr': 2e-3}
    # ])
    # tqdm_bar = tqdm(range(N_epoch), colour = 'blue')
    # # U, idx = sampler(N_sample, V, sample_para, device = self.device)
    # for epoch in tqdm_bar:

    #     total_loss = 0.

    #     for X_batch, Y_batch in dataloader:
    #         optim.zero_grad()

    #         # if not fix_sample:
    #         #     U, idx = sampler(N_sample, V, sample_para, device = self.device)
    #         L = model.loss(X_batch, Y_batch)
    #         L.backward()

    #         L = model.loss(X_batch, Y_batch)
    #         optim.step()
    #         total_loss += L

    #     tqdm_bar.set_postfix(loss = f'{total_loss.item():.4f}')
    #     if epoch % 10 == 9:
    #         Y_ = model.score(X_test[0:2000])
    #         tqdm_bar.write(f'{(torch.sum(torch.argmax(Y_, dim = 1) == torch.argmax(Y_test[0:2000], dim = 1)) / Y_.size(0)).item():.4f}')

    #     if epoch % 50 == 49:
    #         res = 0
    #         batch_size = 2500
    #         for _ in range(0, 10000, batch_size):
    #             Y_ = model.score(X_test[_ : _ + batch_size])
    #             res += torch.sum(torch.argmax(Y_, dim = 1) == torch.argmax(Y_test[_ : _ + batch_size], dim = 1)) / Y_.size(0)
    #         res /= 4
    #         tqdm_bar.write(blue(f'{res:.4f}'))



    # res = 0
    # batch_size = 2500
    # for _ in range(0, 10000, 2500):
    #     Y_ = model.score(X_test[_ : _ + 2500])
    #     res += torch.sum(torch.argmax(Y_, dim = 1) == torch.argmax(Y_test[_ : _ + 2500], dim = 1)) / Y_.size(0)
    # print(res / 4)


    # print(model.W_dif)
    # print(model.W_dot)

    # print(Y_)

    # exit(0)
    #

    memorize_chart()
    exit(0)

    V = memory.gen_continuous(N_memory, (dim,), lb, rb, device = cuda)
    # print(f'mask {alpha}, bias {mean}, noise {std}')
    U, idx = memory.make_tests(N_test, V, (alpha, mean, std, lb, rb), device = cuda)

    print((U - V[idx]).pow(2).sum(dim = 1).sqrt().mean())

    models = []
    
    # model0 = SpiderOld(V, cuda, False, False)
    # model0.train(
    #     V,
    #     N_epoch = 200,
    #     optimizer = torch.optim.Adam,
    #     learning_rate = 0.1,
    #     fix_sample = False,
    #     N_sample = 256,
    #     sampler = memory.make_tests,
    #     sample_para = (alpha, mean, std, lb, rb),
    #     tqdm = tqdm
    # )
    # models.append(model0)

    model1 = Spider(V, cuda, False, False)
    model1.train(
        V,
        N_epoch = 200,
        optimizer = torch.optim.Adam,
        learning_rate = 0.1,
        fix_sample = False,
        N_sample = 256,
        sampler = memory.make_tests,
        sample_para = (alpha, mean, std, lb, rb),
        tqdm = tqdm
    )
    models.append(model1)

    model2 = SpiderNew(V, cuda, False, False)
    model2.train(
        V,
        N_epoch = 200,
        optimizer = torch.optim.Adam,
        learning_rate = 0.1,
        fix_sample = False,
        N_sample = 256,
        sampler = memory.make_tests,
        sample_para = (alpha, mean, std, lb, rb),
        tqdm = tqdm
    )
    models.append(model2)

    # model2 = UniformHopfield(V, cuda)
    # model2.train(
    #     V,
    #     N_epoch = 500,
    #     optimizer = torch.optim.SGD,
    #     learning_rate = 10,
    #     tqdm = tqdm
    # )
    # models.append(model2)

    model3 = KernelizedHopfield(V, cuda)
    model3.train(
        V,
        N_epoch = 1000,
        optimizer = torch.optim.Adam,
        learning_rate = 0.0001,
        fix_sample = False,
        N_sample = 256,
        sampler = memory.make_tests,
        sample_para = (alpha, mean, std, lb, rb),
        tqdm = tqdm
    )
    models.append(model3)

    model4 = KernelizedHopfield(V, cuda)
    model4.train(
        V,
        N_epoch = 500,
        optimizer = torch.optim.Adam,
        learning_rate = 0.0005,
        fix_sample = False,
        N_sample = 256,
        sampler = memory.make_tests,
        sample_para = (alpha, mean, std, lb, rb),
        tqdm = tqdm
    )
    models.append(model4)

    for model in models:
        W = model(U)
        acc, mse = test.statistics(V, W, idx, test.find_match(V, W, nn.MSELoss))
        print(green(f'{acc:.4f}\t{mse:.4f}'))

    print()
    
    ids = test.find_match(V, U, nn.MSELoss)
    acc, mse = test.statistics(V, V[ids], idx, ids)
    print(f'{acc:.4f}\t{mse:.4f}')

    ids = test.find_match(V, U, nn.L1Loss)
    acc, mse = test.statistics(V, V[ids], idx, ids)
    print(f'{acc:.4f}\t{mse:.4f}')

    W = torch.softmax(U @ V.T, dim = 1) @ V
    acc, mse = test.statistics(V, W, idx, test.find_match(V, W, nn.MSELoss))
    print(f'{acc:.4f}\t{mse:.4f}')

