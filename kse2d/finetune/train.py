import random
import sys
from pathlib import Path

import torch
import torch.optim as optim

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fluid_data import evaluate, load_finetune

EPS = 1e-7


def train(config, net):
    device = config.device
    size, num_train = config.size, config.num_train
    train_data, train_param, train_step, val_set, test_set = load_finetune(config, "kse2d")
    optimizer = optim.Adam(net.parameters(), config.lr, weight_decay=config.weight_decay)
    torch.optim.lr_scheduler.OneCycleLR(optimizer, total_steps=config.num_iterations + 1, max_lr=config.lr)

    print('-----------START_VAL_ERROR-----------')
    val_error = evaluate(config, net, *val_set)
    print('-----------START_TEST_ERROR-----------')
    evaluate(config, net, *test_set)
    torch.save(net.state_dict(), f'model/{config.model_name}.pt')
    for step in range(config.num_iterations):
        net.train()
        w0 = torch.zeros(train_data.shape[0], size, size, 1, device=device)
        w_gth1 = torch.zeros(train_data.shape[0], size, size, 1, device=device)
        w_gth2 = torch.zeros(train_data.shape[0], size, size, 1, device=device)
        for i in range(num_train):
            t = random.randint(0, train_data.shape[-1] - 2 * train_step - 1)
            w0[i, ..., 0] = train_data[i, ..., t].to(device)
            w_gth1[i, ..., 0] = train_data[i, ..., t + train_step].to(device)
            w_gth2[i, ..., 0] = train_data[i, ..., t + 2 * train_step].to(device)
        w_pre = net(w0, train_param)[..., -1:]
        loss = torch.square(w_pre - w_gth1).mean()
        loss = (loss + EPS).sqrt()
        w_pre = net(w_pre, train_param)[..., -1:]
        loss = loss + (torch.square(w_pre - w_gth2).mean() + EPS).sqrt()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step % 10 == 0:
            print(step, '########################')
            print('training loss', step, loss.detach().item())
            print('-----------VAL_ERROR-----------')
            val_error_now = evaluate(config, net, *val_set)
            if val_error_now < val_error:
                val_error = val_error_now
                print('-----------TEST_ERROR-----------')
                evaluate(config, net, *test_set)
                print('-----------SAVING NEW MODEL-----------')
                torch.save(net.state_dict(), f'model/{config.model_name}.pt')
            sys.stdout.flush()
    print('----------------------------FINAL_RESULT-----------------------------')
    net.load_state_dict(torch.load(f'model/{config.model_name}.pt', weights_only=True))
    evaluate(config, net, *test_set)
    sys.stdout.flush()
