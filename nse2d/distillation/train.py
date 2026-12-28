import copy
import math
import sys
from pathlib import Path

import torch
import torch.optim as optim

from tools import Force_generation, Init_generation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fluid_data import evaluate, load_split

EPS = 1e-7


def train(config, net_t, net_s):
    device = config.device
    size, batch_size = config.size, config.batch_size
    student_size = config.student_size
    student_sub = max(1, size // student_size)
    test_data, test_param, _ = load_split(
        config.data_path, "nse2d", config.data_name, "test", student_size, config.rollout_DT
    )
    lognu_min, lognu_max = math.log10(500), math.log10(2500)
    max_frequency, amplitude_range = 10, (-0.5, 0.5)
    GRF = Init_generation(size, device=device, dtype=torch.float32)
    F_Sampler = Force_generation(
        size, max_frequency=max_frequency, amplitude_range=amplitude_range, device=device
    )

    teacher_step = round(config.rollout_DT / config.rollout_DT_teacher)

    num_iterations = config.num_iterations
    net_s = net_s.to(device)
    optimizer = optim.Adam(net_s.parameters(), config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, total_steps=config.num_iterations + 1, max_lr=config.lr
    )

    for step in range(num_iterations + 1):
        w0_train, f_train = GRF(batch_size)[..., None], F_Sampler(batch_size)[..., None]
        nu_train = -lognu_min - (lognu_max - lognu_min) * torch.rand(batch_size).to(device)
        param = torch.concat([f_train, nu_train.reshape(-1, 1, 1, 1) * torch.ones_like(f_train)], dim=-1)
        w_gth = copy.copy(w0_train)
        net_t.eval()
        with torch.no_grad():
            for i in range(teacher_step):
                w_gth = net_t(w_gth, param).detach()[..., -1:]
        w_gth = w_gth[:, ::student_sub, ::student_sub, ...]
        w0_train = w0_train[:, ::student_sub, ::student_sub, ...]
        param = param[:, ::student_sub, ::student_sub, ...]
        for _ in range(10):
            net_s.train()
            w_s = net_s(w0_train, param)
            loss = torch.mean((w_s - w_gth) ** 2 + EPS).sqrt()

            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        scheduler.step()

        if step % 10 == 0:
            print('training loss', step, loss.detach().item())
            torch.save(net_s.state_dict(), f'model/{config.model_name}.pt')
            evaluate(config, net_s, test_data, test_param)
        sys.stdout.flush()
    print('----------------------------FINAL_RESULT-----------------------------')
    net_s.load_state_dict(torch.load(f'model/{config.model_name}.pt', weights_only=True))
    evaluate(config, net_s, test_data, test_param)
    sys.stdout.flush()
