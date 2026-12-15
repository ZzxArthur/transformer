import torch

def apply_rope(x, position):
    head_dim = x.shape[-1]
    frequencies = [10000 ** (-2 * i / head_dim) for i in range(head_dim // 2)]
    result = torch.zeros_like(x)

    for t in range(x.shape[2]):
        for i in range(x.shape[3] // 2):
            a = x[:, :, t, 2 * i]
            b = x[:, :, t, 2 * i + 1]

            angle = position[t] * frequencies[i]
            cos_angle = torch.cos(angle)
            sin_angle = torch.sin(angle)

            # Compute a_new and b_new using the rotation formulas.
            a_new = a * cos_angle - b * sin_angle
            b_new = a * sin_angle + b * cos_angle

            result[:, :, t, 2 * i] = a_new
            result[:, :, t, 2 * i + 1] = b_new
    return result


if __name__ == "__main__":
    torch.manual_seed(42)
    x = torch.randn(1, 2, 4, 8)
    positions = torch.arange(4, dtype=torch.long)
    result = apply_rope(x[:, :, 2:], positions[2:])
    print(result.shape)  # torch.Size([1, 2, 2, 8])
