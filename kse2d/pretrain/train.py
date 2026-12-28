import sys
from pathlib import Path

import torch
import torch.optim as optim

from psm_loss import PSM_loss
from tools import Init_generation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fluid_data import evaluate, load_split


def val(config, net, w_0, val_param):
    net.eval()
    w_pre = torch.cat([w_0, net(w_0, val_param).detach()], dim=-1)
    physics_loss = PSM_loss(w_pre, val_param, config.rollout_DT, config.loss_mode)
    return physics_loss.item()


def train(config, net):
    device = config.device
    size, batch_size = config.size, config.batch_size
    test_data, test_param, _ = load_split(
        config.data_path, "kse2d", config.data_name, "test", size, config.rollout_DT
    )
    param1 = param2 = (0.1, 0.5)
    GRF = Init_generation(size, device=device, dtype=torch.float32)

    val_size = config.val_size
    w0_val = GRF(val_size)[..., None]
    val_param = torch.ones(val_size, 2, device=device)
    val_param[:, 0] = (param1[1] - param1[0]) * torch.rand(val_size, device=device) + param1[0]
    val_param[:, 1] = (param2[1] - param2[0]) * torch.rand(val_size, device=device) + param2[0]

    loss_mode = config.loss_mode
    assert loss_mode == 'cn' or loss_mode == 'mid'
    rollout_DT = config.rollout_DT

    num_iterations = config.num_iterations
    net = net.to(device)
    val_error = 1e10
    optimizer = optim.Adam(net.parameters(), config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, total_steps=config.num_iterations + 1, max_lr=config.lr
    )

    for step in range(num_iterations + 1):
        net.train()
        w0_train = GRF(
            batch_size,
        )[..., None]
        param = torch.ones(batch_size, 2, device=device)
        param[:, 0] = (param1[1] - param1[0]) * torch.rand(batch_size, device=device) + param1[0]
        param[:, 1] = (param2[1] - param2[0]) * torch.rand(batch_size, device=device) + param2[0]

        w_pre = net(w0_train, param)
        w_pre = torch.concat([w0_train, w_pre], dim=-1)
        loss = PSM_loss(w_pre, param, rollout_DT, loss_mode)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()

        if step % 100 == 0:
            print('training loss', step, loss.detach().item())
            val_error_now = val(config, net, w0_val, val_param)
            print('validation physics loss', step, val_error_now)
            if val_error_now < val_error:
                val_error = val_error_now
                print('-----------SAVING NEW MODEL-----------')
                torch.save(net.state_dict(), f'model/{config.model_name}.pt')
                evaluate(config, net, test_data, test_param)
            sys.stdout.flush()
    print('----------------------------FINAL_RESULT-----------------------------')
    net.load_state_dict(torch.load(f'model/{config.model_name}.pt', weights_only=True))
    evaluate(config, net, test_data, test_param)
    sys.stdout.flush()
