import torch
import torch.nn as nn
import torch.nn.functional as F

def gram_matrix(input):
    b, c, h, w = input.size()
    features = input.view(b, c, h * w)
    return torch.bmm(features, features.transpose(1, 2))

class ContentLoss(nn.Module):
    def __init__(self, target):
        super().__init__()
        self.target = target.detach()

    def forward(self, input):
        b, c, h, w = input.size()
        diff = input - self.target
        loss_per_sample = diff.pow(2).sum(dim=(1, 2, 3)) / (2.0 * c * h * w)
        return loss_per_sample.mean()

class StyleLoss(nn.Module):
    def __init__(self, target_feature):
        super().__init__()
        self.target = gram_matrix(target_feature).detach()

    def forward(self, input):
        b, c, h, w = input.size()
        m = h * w
        G = gram_matrix(input)
        diff = G - self.target
        loss_per_sample = diff.pow(2).sum(dim=(1, 2)) / (4.0 * (c ** 2) * (m ** 2))
        return loss_per_sample.mean()

class LaplacianLoss(nn.Module):
    def __init__(self, device):
        super().__init__()
        k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32, device=device)
        self.kernel = k.unsqueeze(0).unsqueeze(0).expand(3, 1, 3, 3)
        self.device = device

    def forward(self, input, target):
        lap_in = F.conv2d(input, self.kernel, groups=3, padding=1)
        lap_target = F.conv2d(target, self.kernel, groups=3, padding=1)
        return F.mse_loss(lap_in, lap_target)
