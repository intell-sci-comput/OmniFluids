from tools import Init_generation, Force_generation

import math
import sys
import copy
import json
import random
import numpy as np
import torch
import torch.optim as optim
import matplotlib.pyplot as plt
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
plt.rcParams["animation.html"] = "jshtml"


EPS = 1e-7

def test(config, net, test_data, test_param, test_data_dict):
    device = config.device
    T_final = test_data_dict['T']
    rollout_DT = config.rollout_DT
    total_iter = round(T_final / rollout_DT)
    w_0 = test_data[..., 0, :]
    net.eval()
    w_pre = w_0[..., None]
    rela_err = []
    with torch.no_grad():
        for time_step in range(total_iter):
            w_pre = net(w_pre[..., -1], test_param).detach()
            w_t = test_data[..., time_step+1, :]
            rela_err.append((torch.norm((w_pre[..., -1]- w_t).reshape(w_pre.shape[0], -1), dim=1) / torch.norm(w_t.reshape(w_pre.shape[0], -1), dim=1)).mean().item())
            print(time_step, 'relative l_2 error', rela_err[time_step])
    print('Training_Domain Mean Relative l_2 Error', np.mean(rela_err))
    sys.stdout.flush()
    return np.mean(rela_err)

def train(config, net):
    device = config.device
    data_name = config.data_name

    data_dict_path = config.data_path+f'log/cfg_test{data_name}.txt'
    with open(data_dict_path, 'r') as file:
        file_content = file.read()
    test_data_dict = json.loads(file_content)

    data_dict_path = config.data_path+f'log/cfg_val{data_name}.txt'
    with open(data_dict_path, 'r') as file:
        file_content = file.read()
    val_data_dict = json.loads(file_content)

    data_dict_path = config.data_path+f'log/cfg_train{data_name}.txt'
    with open(data_dict_path, 'r') as file:
        file_content = file.read()
    train_data_dict = json.loads(file_content)

    data_size = test_data_dict['s'] // test_data_dict['sub']
    size = config.size
    sub = max(1, data_size//size)
    num_train = config.num_train

    data_ratio = test_data_dict['record_ratio']
    rollout_DT = config.rollout_DT
    sub_t = round(data_ratio / (1.0/rollout_DT))

    train_data = torch.load(config.data_path+f'dataset/data_train{data_name}')[:num_train, ::sub, ::sub, ::sub, ].float().to(device)
    train_param = torch.load(config.data_path+f'dataset/visc_train{data_name}')[:num_train].float().to(device)
    print(train_data.shape)
    test_data = torch.load(config.data_path+f'dataset/data_test{data_name}')[:, ::sub, ::sub, ::sub, ::sub_t].float().to(device)
    test_param = torch.load(config.data_path+f'dataset/visc_test{data_name}').float().to(device)
    print(test_data.shape)
    val_data = torch.load(config.data_path+f'dataset/data_val{data_name}')[:, ::sub, ::sub, ::sub,  ::sub_t].float().to(device)[:2]
    val_param = torch.load(config.data_path+f'dataset/visc_val{data_name}').float().to(device)[:2]
    print(val_data.shape)

    rollout_DT = config.rollout_DT
    train_step = round(train_data_dict['record_ratio'] / (1.0/rollout_DT))
    optimizer = optim.Adam(net.parameters(), config.lr, weight_decay=config.weight_decay)

    print('-----------START_VAL_ERROR-----------')
    val_error = test(config, net, val_data, val_param, val_data_dict)
    print('-----------START_TEST_ERROR-----------')
    test_error = test(config, net, test_data, test_param, test_data_dict)
    torch.save(net.state_dict(), f'model/{config.model_name}.pt')
    for step in range(config.num_iterations):
        net.train()
        idx = [random.randint(0, num_train-1) for _ in range(config.batch_size)]
        w0 = torch.zeros(config.batch_size, size, size, size, 3, 1, device=device)
        w_gth1 = torch.zeros(config.batch_size, size, size, size, 3, 1, device=device)
        for i in range(config.batch_size):
            t = random.randint(0, train_data.shape[-2] - 1 * train_step -1)
            w0[i, ..., 0] = train_data[idx[i], ..., t, :].to(device)
            w_gth1[i, ..., 0] = train_data[idx[i], ..., t+train_step, :].to(device)
        w_pre = net(w0[..., 0], train_param[idx])[..., -1:]
        loss = torch.square(w_pre - w_gth1).mean()
        loss = (loss + EPS).sqrt()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step % 10 == 0:
            print(step, '########################')
            print('training loss', step, loss.detach().item())
            print('-----------VAL_ERROR-----------')
            val_error_now = test(config, net, val_data, val_param, val_data_dict)
            if val_error_now < val_error:
                val_error = val_error_now
                print('-----------TEST_ERROR-----------')
                test(config, net, test_data, test_param, test_data_dict)
                print('-----------SAVING NEW MODEL-----------')
                torch.save(net.state_dict(), f'model/{config.model_name}.pt')
            sys.stdout.flush()
    print('----------------------------FINAL_RESULT-----------------------------')
    net.load_state_dict(torch.load(f'model/{config.model_name}.pt'))
    test(config, net, test_data, test_param, test_data_dict)
    sys.stdout.flush()
