# losses/laplacian.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class LaplacianLoss(nn.Module):
    def __init__(self, device):
        super(LaplacianLoss, self).__init__()
        # 定义拉普拉斯卷积核
        self.kernel = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], 
                                   dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
        self.loss_fn = nn.MSELoss()

    def laplacian_filter(self, x):
        # 对每个通道分别进行卷积
        c = x.shape[1]
        kernel = self.kernel.expand(c, 1, 3, 3)
        return F.conv2d(x, kernel, groups=c, padding=1)

    def forward(self, input_img, target_img):
        # 计算输入和目标的拉普拉斯响应图之间的差异
        lap_input = self.laplacian_filter(input_img)
        lap_target = self.laplacian_filter(target_img)
        return self.loss_fn(lap_input, lap_target)