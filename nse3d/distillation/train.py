from tools import Init_generation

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
    device_test = config.device_test
    net = net.to(device_test)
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
    net = net.to(device)


def train(config, net_t, net_s):
    device = config.device
    data_name = config.data_name
    data_dict_path = config.data_path+f'log/cfg_test{data_name}.txt'
    with open(data_dict_path, 'r') as file:
        file_content = file.read()
    test_data_dict = json.loads(file_content)
    lognu_min, lognu_max = math.log10(test_data_dict['re'][0]), math.log10(test_data_dict['re'][1])
    data_size = test_data_dict['s'] // test_data_dict['sub']
    batch_size = config.batch_size
    size = config.size
    student_size = config.student_size
    sub = max(1, data_size//student_size)
    student_sub = max(1, config.size//config.student_size)
    data_ratio = test_data_dict['record_ratio']
    rollout_DT = config.rollout_DT
    sub_t = round(data_ratio / (1.0/rollout_DT))

    test_data = torch.load(config.data_path+f'dataset/data_test{data_name}')[:, ::sub, ::sub, ::sub, ::sub_t].float().to(config.device_test)
    test_param = torch.load(config.data_path+f'dataset/visc_test{data_name}').float().to(config.device_test)
    print(test_data.shape)
    # generate the samplers of w0 and forcing
    GRF = Init_generation(size, device=device)
    rollout_DT = config.rollout_DT   # the length of time interval of each roll-out (for instance 2)
    teacher_step = round(config.rollout_DT / config.rollout_DT_teacher)
    num_iterations = config.num_iterations
    net_s = net_s.to(device)
    # optimizer = optim.AdamW(net.parameters(), config.lr, weight_decay=config.weight_decay)
    optimizer = optim.Adam(net_s.parameters(), config.lr, weight_decay=config.weight_decay)
    scheduler =torch.optim.lr_scheduler.OneCycleLR(optimizer, total_steps=config.num_iterations+1, max_lr=config.lr)

    for step in range(num_iterations+1):
        net_s.train()
        u0_x, u0_y, u0_z = GRF.get_divergence_free_field(batch_size)
        nu_train = - lognu_min - (lognu_max - lognu_min) * torch.rand(batch_size).to(device)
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
            loss = torch.mean((u_pre - u_gth)**2 + EPS).sqrt()

            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        sys.stdout.flush()
        if step % 20 == 0:
            print('training loss', step, loss.detach().item())
            torch.save(net_s.state_dict(), f'model/{config.model_name}.pt')
            test(config, net_s, test_data, test_param, test_data_dict)
            sys.stdout.flush()
    print('----------------------------FINAL_RESULT-----------------------------')
    net_s.load_state_dict(torch.load(f'model/{config.model_name}.pt'))
    test(config, net_s, test_data, test_param, test_data_dict)
    sys.stdout.flush()
