import torch

def add_differential_privacy(state_dict, clip_norm=1.0, noise_multiplier=0.05):
    noisy_state = {}
    for key, param in state_dict.items():
        if param.dtype.is_floating_point:
            tensor = param.float().clone()
            norm = torch.norm(tensor)
            scale = min(1.0, clip_norm / (norm + 1e-6))
            clipped = tensor * scale
            noise = torch.normal(0, noise_multiplier * clip_norm, size=tensor.shape)
            noisy_state[key] = (clipped + noise).tolist()
        else:
            noisy_state[key] = param.tolist()
    return noisy_state

def fed_avg(client_weights_list, client_sizes):
    total_samples = sum(client_sizes)
    avg_state = {}
    keys = client_weights_list[0].keys()

    for key in keys:
        weighted_sum = None
        for weights, size in zip(client_weights_list, client_sizes):
            tensor = torch.tensor(weights[key], dtype=torch.float32) * (size / total_samples)
            weighted_sum = tensor if weighted_sum is None else weighted_sum + tensor
        avg_state[key] = weighted_sum
    return avg_state
