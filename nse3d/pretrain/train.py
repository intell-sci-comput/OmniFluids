import math
import sys
from pathlib import Path

import torch
import torch.optim as optim

from psm_loss import PSM_loss
from tools import Init_generation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fluid_data import evaluate, load_split


def train(config, net):
    device = config.device
    size, batch_size = config.size, config.batch_size
    test_data, test_param, _ = load_split(
        config.data_path, "nse3d", config.data_name, "test", size, config.rollout_DT
    )
    lognu_min, lognu_max = math.log10(500), math.log10(2500)
    GRF = Init_generation(size, device=device)
    rollout_DT = config.rollout_DT

    num_iterations = config.num_iterations
    net = net.to(device)

    optimizer = optim.Adam(net.parameters(), config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, total_steps=config.num_iterations + 1, max_lr=config.lr
    )

    for step in range(num_iterations + 1):
        net.train()
        u0_x, u0_y, u0_z = GRF.get_divergence_free_field(batch_size)
        nu_train = -lognu_min - (lognu_max - lognu_min) * torch.rand(batch_size).to(device)
        u0 = torch.concat([u0_x[..., None], u0_y[..., None], u0_z[..., None]], dim=-1)
        u_pre = net(u0, nu_train)
        u_pre = torch.concat([u0[..., None], u_pre], dim=-1)
        loss = PSM_loss(u_pre[..., 0, :], u_pre[..., 1, :], u_pre[..., 2, :], 10**nu_train, rollout_DT)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        sys.stdout.flush()
        if step % 200 == 0:
            print('training loss', step, loss.detach().item())
            torch.save(net.state_dict(), f'model/{config.model_name}.pt')
            evaluate(config, net, test_data, test_param, inference=True)
            sys.stdout.flush()
    print('----------------------------FINAL_RESULT-----------------------------')
    net.load_state_dict(torch.load(f'model/{config.model_name}.pt', weights_only=True))
    evaluate(config, net, test_data, test_param, inference=True)
    sys.stdout.flush()
