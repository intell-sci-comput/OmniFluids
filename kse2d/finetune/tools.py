import os
import random

import numpy as np
import torch

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = True


def parse_filename(cfg, filename):
    parts = filename.split('-')
    for i, part in enumerate(parts):
        if part == 'seed':
            cfg.seed = int(parts[i + 1])
        elif part == 'K':
            cfg.K = int(parts[i + 1])
        elif part == 'T':
            cfg.T = float(parts[i + 1])
        elif part == 'modes':
            cfg.modes = int(parts[i + 1])
        elif part == 'width':
            cfg.width = int(parts[i + 1])
        elif part == 'n_layers':
            cfg.n_layers = int(parts[i + 1])
        elif part == 'input_dim':
            cfg.input_dim = int(parts[i + 1])
        elif part == 'share_weight':
            cfg.share_weight = parts[i + 1] == 'True'


def param_flops(net):
    params = sum(p.numel() * (2 if p.is_complex() else 1) for p in net.parameters())
    print(f"Parameters: {params / 1e6:.3f} M")
    return params
