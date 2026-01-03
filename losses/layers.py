# # losses/layers.py
# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# def gram_matrix(input):
#     b, c, h, w = input.size()
#     features = input.view(b * c, h * w)
#     G = torch.mm(features, features.t())
#     return G.div(b * c * h * w)

# class ContentLoss(nn.Module):
#     def __init__(self, target):
#         super().__init__()
#         self.target = target.detach()
#     def forward(self, input):
#         return F.mse_loss(input, self.target)

# class StyleLoss(nn.Module):
#     def __init__(self, target_feature):
#         super().__init__()
#         self.target = gram_matrix(target_feature).detach()
#     def forward(self, input):
#         G = gram_matrix(input)
#         return F.mse_loss(G, self.target)

# class LaplacianLoss(nn.Module):
#     """
#     LapStyle 的核心：计算拉普拉斯金字塔的差异，强化边缘和纹理细节。
#     """
#     def __init__(self, device):
#         super().__init__()
#         # 定义拉普拉斯核
#         k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32, device=device)
#         self.kernel = k.unsqueeze(0).unsqueeze(0).expand(3, 1, 3, 3)
#         self.device = device

#     def forward(self, input, target):
#         # 这里的 input 和 target 应该是未归一化的图像，或者在该 Loss 内部做适应
#         # 为简化，直接计算特征图差异
#         lap_in = F.conv2d(input, self.kernel, groups=3, padding=1)
#         lap_target = F.conv2d(target, self.kernel, groups=3, padding=1)
#         return F.mse_loss(lap_in, lap_target)
    
import torch
import torch.nn as nn
import torch.nn.functional as F

def gram_matrix(input):
    b, c, h, w = input.size()
    features = input.view(b * c, h * w)
    G = torch.mm(features, features.t())
    
    # === 修改点：去掉除法，或者只除以 Batch Size ===
    # 原来的 G.div(b * c * h * w) 导致数值过小
    return G.div(b)  # 只除以 batch size (通常为1)，保持数值量级

class ContentLoss(nn.Module):
    def __init__(self, target):
        super().__init__()
        # 必须 detach，否则会试图优化目标图片
        self.target = target.detach()
    def forward(self, input):
        return F.mse_loss(input, self.target)

class StyleLoss(nn.Module):
    def __init__(self, target_feature):
        super().__init__()
        self.target = gram_matrix(target_feature).detach()
    def forward(self, input):
        G = gram_matrix(input)
        return F.mse_loss(G, self.target)

class LaplacianLoss(nn.Module):
    def __init__(self, device):
        super().__init__()
        k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32, device=device)
        self.kernel = k.unsqueeze(0).unsqueeze(0).expand(3, 1, 3, 3)
        self.device = device

    def forward(self, input, target):
        # 简单的拉普拉斯边缘差异
        lap_in = F.conv2d(input, self.kernel, groups=3, padding=1)
        lap_target = F.conv2d(target, self.kernel, groups=3, padding=1)
        return F.mse_loss(lap_in, lap_target)