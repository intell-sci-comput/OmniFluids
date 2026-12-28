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


def param_flops(net):
    params = sum(p.numel() * (2 if p.is_complex() else 1) for p in net.parameters())
    print(f"Parameters: {params / 1e6:.3f} M")
    return params
