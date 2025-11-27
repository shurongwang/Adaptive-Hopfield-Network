
import os
import sys
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import torch

from sklearn.cluster import KMeans

def red(s):
    return '\033[31m' + s + '\033[0m'

def green(s):
    return '\033[32m' + s + '\033[0m'

def blue(s):
    return '\033[34m' + s + '\033[0m'

def print_mnist_ansi(t: torch.Tensor):
    """
    Render a 28×28 tensor directly in the terminal.
    Requires a terminal that understands 24-bit ANSI colours.
    """

    d = t.detach().cpu()
    d = d.view(28, 28)
    if d.ndim != 2 or d.shape != (28, 28):
        raise ValueError("expecting a 28×28 tensor")

    reset = "\x1b[0m"
    for row in d:
        line = ""
        for v in row:
            gray = int(v.clamp(0, 1).item() * 255)
            # set background colour to (gray,gray,gray)
            line += f"\x1b[48;2;{gray};{gray};{gray}m  "
        print(line + reset)


def to_ascii(filename, n, m, B = '#', W = '.', thr = 128):
    img = Image.open(filename).convert('L')
    img = img.resize((m, n), Image.Resampling.BILINEAR)

    print(img)

    pixels = img.getdata()
    chars = [B if p < thr else W for p in pixels]

    for i in range(n):
        for j in range(m):
            print(chars[i * m + j], end = '')
        print()
    print()

    return chars

def read_bin(filename, n, m, B = 1, W = -1):
    lines = open(filename, 'r').readlines()
    chars = [W] * (n * m)

    k = 0
    for line in lines:
        line = line.strip('\n ')
        for c in line:
            if c == '1' or c == '#':
                chars[k] = B
            k += 1

    # for i in range(n):
    #     for j in range(m):
    #         print(chars[i * m + j], end = '')
    #     print()
    # print()

    return chars
                

file_dir = os.path.dirname(os.path.abspath(sys.argv[0]))
os.chdir(file_dir)

# path = 'tower.jpg'

# png_to_ascii(img, 60, 150, thr = 150)

if __name__ == '__main__':
    # g = to_ascii('cat.jpeg', 32, 32, thr = 155)
    g = read_bin('cat.txt', 32, 32)
    n = 32
    grid = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            c = g[i * n + j]
            if c == '#':
                grid[i, j] = 1
            else:
                grid[i, j] = 0

    print(grid)
    
    plt.figure(figsize = (n, n))
    plt.imshow(grid, cmap = 'binary', interpolation = 'nearest')
    plt.show()
    

def k_means_clustering(
    V: torch.Tensor,
    N_clusters: int,
):
    X = V.detach().cpu().numpy()
    clusters = KMeans(N_clusters, n_init = 'auto')
    clusters.fit(X)

    centers = torch.from_numpy(clusters.cluster_centers_).to(V.device)
    return centers
    
def random_picker(
    V: torch.Tensor,
    N_memory: int,
):
    return V[torch.randperm(V.size(0), device = V.device)][:N_memory]
