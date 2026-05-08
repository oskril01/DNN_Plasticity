import math
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from collections import defaultdict

def binary_dataset(n: int, dtype=torch.float32, device=None) -> torch.Tensor:
    """
    Return a tensor of shape (2**n, n) containing all n-bit binary numbers
    in increasing order (0 .. 2**n - 1), MSB first.
    """
    N = 1 << n
    vals = torch.arange(N, device=device, dtype=torch.long)        # 0..2**n-1
    bit_positions = torch.arange(n - 1, -1, -1, device=device)     # MSB -> LSB
    bits = (vals.unsqueeze(1) >> bit_positions) & 1                # (N, n) in {0,1}
    return bits.to(dtype)


def network_boolean_function(model: nn.Module,
                             n_bits: int,
                             threshold: float = 0.0,
                             device=None) -> str:
    """
    Evaluate `model` on all {0,1}^n inputs, threshold at `threshold`,
    and return the resulting Boolean function as a '0'/'1' string of
    length 2**n ordered by input integer value.
    """
    if device is None:
        device = next(model.parameters()).device

    X = binary_dataset(n_bits, dtype=torch.float32, device=device)  # 0/1 inputs
    model.eval()
    with torch.no_grad():
        out = model(X)

        # Handle common output shapes
        if out.ndim == 1:
            logits = out
        elif out.shape[-1] == 1:
            logits = out.squeeze(-1)
        elif out.shape[-1] == 2:
            logits = out[..., 1] - out[..., 0]
        else:
            raise ValueError(f"Unexpected model output shape {tuple(out.shape)}")

        bits = (logits > threshold).to(torch.uint8).cpu().numpy().ravel()

    # Convert to '0'/'1' string
    return ''.join('1' if b else '0' for b in bits)


def lz76_phrase_count(s: str) -> int:
    """
    LZ76 exhaustive parsing phrase count.
    At each step, extend the phrase while it appears in the previous
    part of the string; when it becomes new, finalize the phrase.
    """
    n = len(s)
    i = 0
    count = 0
    while i < n:
        L = 1
        # Grow phrase while it has appeared before
        while i + L <= n and s[i:i+L] in s[:i]:
            L += 1
        count += 1
        i += L
    return count


def lz76_complexity(bits) -> float:
    """
    K(x) = log2(n), if x is 0^n or 1^n
           log2(n) * (Nw(x) + Nw(x_rev)) / 2, otherwise

    where Nw(.) is the LZ-76 exhaustive parsing phrase count and n = len(x).
    """
    # Convert various containers to '0'/'1' string
    if isinstance(bits, str):
        s = bits.strip()
        if not set(s) <= {"0", "1"}:
            raise ValueError("String must contain only '0' and '1'.")
    else:
        if hasattr(bits, "detach"):
            bits = bits.detach().cpu().numpy().ravel().tolist()
        s = ''.join('1' if int(b) else '0' for b in bits)

    n = len(s)
    if n == 0:
        return 0.0
    log2n = math.log2(n)

    # constant strings
    if s.count('0') == n or s.count('1') == n:
        return log2n

    fw = lz76_phrase_count(s)
    rv = lz76_phrase_count(s[::-1])
    return log2n * 0.5 * (fw + rv)


class FCN(nn.Module):
    """
    Fully-connected tanh network:
    input -> [Linear + tanh] * num_hidden_layers -> Linear -> output (1 logit)
    """
    def __init__(self, input_size=7, hidden_size=40, num_hidden_layers=10, output_size=1, activation=nn.Tanh()):
        super().__init__()
        layers = [nn.Linear(input_size, hidden_size), activation]
        for _ in range(num_hidden_layers - 1):
            layers += [nn.Linear(hidden_size, hidden_size), activation]
        layers += [nn.Linear(hidden_size, output_size)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def sample_model(sigma_w: float,
                 n_bits: int = 7,
                 hidden: int = 40,
                 layers: int = 10,
                 activation=nn.Tanh(),
                 device=None) -> nn.Module:
    """
    Sample a network from the parameter prior:

    weights in layer l: N(0, sigma_w^2 / N_l)      where N_l = width of layer l
    biases in layer l: N(0, 0.1 * sigma_w^2 / N_l)
    """
    if device is None:
        device = torch.device('cpu')

    model = FCN(input_size=n_bits, hidden_size=hidden,
                num_hidden_layers=layers, output_size=1, activation=activation).to(device)

    for m in model.modules():
        if isinstance(m, nn.Linear):
            width = m.out_features
            w_std = sigma_w / math.sqrt(width)                   # sqrt(sigma_w^2 / N_l)
            b_std = math.sqrt(0.1) * sigma_w / math.sqrt(width)  # sqrt(0.1*sigma_w^2 / N_l)
            with torch.no_grad():
                m.weight.normal_(mean=0.0, std=w_std)
                if m.bias is not None:
                    m.bias.normal_(mean=0.0, std=b_std)
    return model


def sample_model_jaynes(
        sigma_w: float = 1.0,
        n_bits: int = 7,
        hidden: int = 40,
        layers: int = 10,
        activation=nn.ReLU(),
        device=None,
        sigma_logw: float = 0.5,
        sigma_logb: float = 0.5,
    ) -> nn.Module:
    """
    Jaynes-style lognormal prior, matched in variance to the old Gaussian prior.

    Old prior:
        w_ij ~ N(0, sigma_w^2 / fan_in)
        b_j  ~ N(0, 0.1 * sigma_w^2 / fan_in)

    New prior:
        w_ij = s_ij * exp(Z_ij),  Z_ij ~ N(mu_l, sigma_logw^2)
        b_j  = t_j  * exp(U_j),   U_j  ~ N(mu_l^b, sigma_logb^2)

    where mu_l, mu_l^b are chosen so that Var(w_ij) and Var(b_j)
    match the Gaussian target for each layer.
    """

    if device is None:
        device = torch.device("cpu")

    model = FCN(input_size=n_bits, hidden_size=hidden,
                num_hidden_layers=layers, output_size=1,
                activation=activation).to(device)

    for m in model.modules():
        if isinstance(m, nn.Linear):
            fan_in = m.weight.shape[1]

            # target variances (same as Gaussian prior)
            var_w_target = sigma_w**2 / fan_in
            var_b_target = 0.1 * sigma_w**2 / fan_in

            # solve for mu_l so that E[w^2] = var_w_target
            # E[w^2] = exp(2*mu_l + 2*sigma_logw^2)
            if var_w_target <= 0:
                raise ValueError("Non-positive target variance for weights.")
            mu_l = 0.5 * math.log(var_w_target) - (sigma_logw**2)

            # similarly for biases
            if var_b_target <= 0:
                raise ValueError("Non-positive target variance for biases.")
            mu_l_b = 0.5 * math.log(var_b_target) - (sigma_logb**2)

            with torch.no_grad():
                # sample magnitudes from lognormal
                w_mag = torch.distributions.LogNormal(
                    loc=mu_l, scale=sigma_logw
                ).sample(m.weight.shape).to(device)

                # random ± signs
                w_sign = (torch.randint_like(w_mag, low=0, high=2).float() * 2 - 1.0)
                m.weight.copy_(w_sign * w_mag)

                if m.bias is not None:
                    b_mag = torch.distributions.LogNormal(
                        loc=mu_l_b, scale=sigma_logb
                    ).sample(m.bias.shape).to(device)
                    b_sign = (torch.randint_like(b_mag, low=0, high=2).float() * 2 - 1.0)
                    m.bias.copy_(b_sign * b_mag)

    return model


def sample_function_distribution(n_bits: int = 7,
                                 num_models: int = 50000,
                                 sigma_w: float = 1.0,
                                 activation=nn.Tanh(),
                                 sample_model=sample_model,
                                 device=None):
    """
    Sample `num_models` networks from the prior and return:
        - counts: dict mapping bitstring f -> count
        - n_bits: the input dimension (for convenience)
    """
    if device is None:
        device = torch.device('cpu')

    counts = defaultdict(int)
    for i in range(num_models):
        model = sample_model(sigma_w=sigma_w, n_bits=n_bits, device=device, activation=activation)
        f_str = network_boolean_function(model, n_bits=n_bits,
                                         threshold=0.0, device=device)
        counts[f_str] += 1

        if (i + 1) % 1000 == 0:
            print(f"Sampled {i+1}/{num_models} networks", end="\r")

    print()
    return counts, n_bits