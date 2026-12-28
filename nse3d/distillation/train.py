import copy
import math
import sys
from pathlib import Path

import torch
import torch.optim as optim

from tools import Init_generation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fluid_data import evaluate, load_split

EPS = 1e-7


def train(config, net_t, net_s):
    device = config.device
    size, batch_size = config.size, config.batch_size
    student_size = config.student_size
    student_sub = max(1, size // student_size)
    test_data, test_param, _ = load_split(
        config.data_path, "nse3d", config.data_name, "test", student_size, config.rollout_DT
    )
    lognu_min, lognu_max = math.log10(500), math.log10(2500)
    GRF = Init_generation(size, device=device)
    teacher_step = round(config.rollout_DT / config.rollout_DT_teacher)
    num_iterations = config.num_iterations
    net_s = net_s.to(device)

    optimizer = optim.Adam(net_s.parameters(), config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, total_steps=config.num_iterations + 1, max_lr=config.lr
    )

    for step in range(num_iterations + 1):
        net_s.train()
        u0_x, u0_y, u0_z = GRF.get_divergence_free_field(batch_size)
        nu_train = -lognu_min - (lognu_max - lognu_min) * torch.rand(batch_size).to(device)
        u0 = torch.concat([u0_x[..., None], u0_y[..., None], u0_z[..., None]], dim=-1)
        u_gth = copy.copy(u0)
        with torch.no_grad():
            net_t.eval()
            for i in range(teacher_step):
                u_gth = net_t(u_gth, nu_train, inference=True).detach()[..., -1]
        u_gth = u_gth[:, ::student_sub, ::student_sub, ::student_sub, :, None]

        u0 = u0[..., ::student_sub, ::student_sub, ::student_sub, :]
        for _ in range(10):
            net_s.train()
            u_pre = net_s(u0, nu_train)
            loss = torch.mean((u_pre - u_gth) ** 2 + EPS).sqrt()

            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        sys.stdout.flush()
        if step % 20 == 0:
            print('training loss', step, loss.detach().item())
            torch.save(net_s.state_dict(), f'model/{config.model_name}.pt')
            evaluate(config, net_s, test_data, test_param)
            sys.stdout.flush()
    print('----------------------------FINAL_RESULT-----------------------------')
    net_s.load_state_dict(torch.load(f'model/{config.model_name}.pt', weights_only=True))
    evaluate(config, net_s, test_data, test_param)
    sys.stdout.flush()
