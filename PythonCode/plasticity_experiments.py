from PythonCode.complexity_tools import sample_model, sample_model_jaynes
import torch
import torch.nn as nn
import numpy as np


def single_plasticity_experiment(
    X, Y1, Y2,
    tfinal: int,
    learning_rate: float,
    deltaT: int,
    model=None,
    sigma_w=1, n_bits=7, hidden=40, layers=10, device=None,
    tolerance=1e-4,                # pretrain loss target
    stop_tol=1e-3,                 # per-epoch mean diff between consecutive periods
    window=5,                      # how many consecutive periods must match
    max_pretrain_steps=20000,      # guard the pretrain loop
    sample_model=sample_model,
    activation=nn.Tanh(),
):
    device = torch.device(device) if device is not None else torch.device("cpu")

    model = sample_model(sigma_w=sigma_w, n_bits=n_bits, hidden=hidden, layers=layers, device=device, activation=activation)
    model.to(device)

    X  = X.float().to(device)
    Y1 = Y1.float().view(-1, 1).to(device)
    Y2 = Y2.float().view(-1, 1).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    # ---------- Pretrain on Y1 ----------
    model.train()
    pre_steps = 0
    while True:
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(X), Y1)
        if loss.item() <= tolerance or pre_steps >= max_pretrain_steps:
            break
        loss.backward(); optimizer.step()
        pre_steps += 1

    # ---------- Alternating training ----------
    period = 2 * deltaT                   # full cycle (Y1-block + Y2-block)
    num_periods = tfinal // period
    T = num_periods * period              # we’ll only log full periods
    trajectory = torch.zeros((T, 2), device="cpu")   # [t, (loss_Y1, loss_Y2)]

    step = 0
    matched_streak = 0                    # count consecutive period matches

    for cyc in range(num_periods):
        for block_idx in range(2):        # 0: Y1 block, 1: Y2 block
            Y = Y1 if (block_idx == 0) else Y2
            for _ in range(deltaT):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                out = model(X)
                loss = criterion(out, Y)
                loss.backward(); optimizer.step()

                # log both task losses
                model.eval()
                with torch.no_grad():
                    loss_Y1 = criterion(model(X), Y1).item()
                    loss_Y2 = criterion(model(X), Y2).item()
                trajectory[step, 0] = loss_Y1
                trajectory[step, 1] = loss_Y2
                step += 1

        # ---------- periodicity check once we have at least 2 full periods ----------
        if step >= 2 * period:
            last = trajectory[step - period: step]             # shape [period, 2]
            prev = trajectory[step - 2*period: step - period]  # shape [period, 2]
            # mean absolute per-epoch diff across both losses
            mean_diff = torch.mean(torch.abs(last - prev)**2).item()

            if mean_diff <= stop_tol:
                matched_streak += 1
            else:
                matched_streak = 0

            # require 'window' consecutive matching periods to declare steady periodicity
            if matched_streak >= window:
                return trajectory[:step].clone()

    return trajectory[:step].clone()


def get_utopia_information(X, Y1, Y2, lr, deltaT, sample_model=sample_model, MC_runs = 5):
    final_utopias = np.zeros((MC_runs))
    final_variations = np.zeros((MC_runs))
    lengths = np.zeros((MC_runs))

    for i in range(MC_runs):
        traj = single_plasticity_experiment(X, Y1, Y2, 
                                    tfinal = 5000,
                                    learning_rate = lr, 
                                    deltaT = deltaT,
                                    activation=nn.Tanh(),
                                    sample_model=sample_model
                                    )

        traj = traj.numpy()  # convert to numpy array first
        traj = np.exp(-traj)  # convert losses to accuracies
        utopia_dist = np.linalg.norm(traj - np.array([1,1]), axis=1)
        final_utopia = np.mean(utopia_dist[-2*deltaT:])

        # Get the range in the last 2*deltaT trajectory points
        final_variation = np.max(traj[-2*deltaT:,0]) - np.min(traj[-2*deltaT:,0])

        final_utopias[i] = final_utopia
        final_variations[i] = final_variation
        lengths[i] = traj.shape[0]

    return final_utopias, final_variations, lengths