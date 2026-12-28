# OmniFluids

Code accompanying **Modeling Fluid Dynamics with Physics Pre-trained Operator Learning**, by Rui Zhang, Qi Meng, Han Wan, Mengtao Yan, Zeyu Li, Wang Han, Yang Liu, Zhi-Ming Ma and Hao Sun.

OmniFluids combines physics-only pre-training across flow conditions, operator distillation and adaptation using a small number of target trajectories.

## Setup

Use Python 3.10 and run `python -m pip install -r requirements.txt`.

Extract the datasets into `data/` or specify `--data_root PATH`.

```text
data/
├── KSE_2D/
├── NSE_2D/
├── NSE_3D/
└── Channel_3D/
```

## 3D NSE example

Run from the repository root. Replace the checkpoint names with the files saved at each stage.

```bash
python nse3d/pretrain/main.py
python nse3d/distillation/main.py --teacher_checkpoint TEACHER.pt
python nse3d/finetune/main.py --data_name Re3000 --model_path STUDENT.pt
python evaluate_periodic.py --benchmark nse3d --data_name Re3000 --checkpoint TUNED.pt --output metrics.json
```
