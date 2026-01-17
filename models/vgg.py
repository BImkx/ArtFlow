# models/vgg.py
import torch
import torch.nn as nn
import torchvision.models as models

# VGG 标准参数
VGG_MEAN = [0.485, 0.456, 0.406]
VGG_STD = [0.229, 0.224, 0.225]

class VGG19Encoder(nn.Module):
    def __init__(self, device='cpu'):
        super().__init__()
        # --- 修改点 1: 解决 UserWarning ---
        weights = models.VGG19_Weights.DEFAULT
        vgg = models.vgg19(weights=weights).features
        
        self.layer_map = {
            '0': 'conv1_1', '5': 'conv2_1', '10': 'conv3_1', 
            '19': 'conv4_1', '21': 'conv4_2', '28': 'conv5_1'
        }
        
        # 替换 MaxPool 为 AvgPool (Gatys 论文核心建议，改善梯度流)
        layers = []
        for layer in vgg.children():
            if isinstance(layer, nn.MaxPool2d):
                layers.append(nn.AvgPool2d(kernel_size=2, stride=2, padding=0))
            else:
                layers.append(layer)
        
        self.model = nn.Sequential(*layers[:29]).to(device).eval()
        for p in self.model.parameters(): p.requires_grad = False
        
        # 注册均值和方差用于内部归一化
        self.register_buffer('mean', torch.tensor(VGG_MEAN).view(1, 3, 1, 1).to(device))
        self.register_buffer('std', torch.tensor(VGG_STD).view(1, 3, 1, 1).to(device))
        
    def forward(self, x):
        # --- 修改点 2: 内部归一化 ---
        # 输入 x 是 [0, 1]，这里将其转换为 VGG 需要的分布
        x = (x - self.mean) / self.std
        
        features = {}
        for name, layer in self.model._modules.items():
            x = layer(x)
            if name in self.layer_map:
                features[self.layer_map[name]] = x
        return features