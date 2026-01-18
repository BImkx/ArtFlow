import torch
import torch.nn as nn
import torch.nn.functional as F

class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.ReflectionPad2d(1), 
            nn.Conv2d(channels, channels, 3), 
            nn.InstanceNorm2d(channels), 
            nn.ReLU(True),
            nn.ReflectionPad2d(1), 
            nn.Conv2d(channels, channels, 3), 
            nn.InstanceNorm2d(channels)
        )
    def forward(self, x): return x + self.conv(x)

class UpsampleConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, upsample=None):
        super().__init__()
        self.upsample = upsample
        reflection_padding = kernel_size // 2
        self.reflection_pad = nn.ReflectionPad2d(reflection_padding)
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride)

    def forward(self, x):
        x_in = x
        if self.upsample:
            x_in = F.interpolate(x_in, scale_factor=self.upsample, mode='bilinear', align_corners=False)
        out = self.reflection_pad(x_in)
        out = self.conv2d(out)
        return out

class TransformerNet(nn.Module):
    def __init__(self):
        super().__init__()
        # 初始卷积
        self.conv1 = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(3, 32, 9, stride=1), nn.InstanceNorm2d(32), nn.ReLU(True))
        # 下采样
        self.down1 = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(32, 64, 3, stride=2), nn.InstanceNorm2d(64), nn.ReLU(True))
        self.down2 = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(64, 128, 3, stride=2), nn.InstanceNorm2d(128), nn.ReLU(True))
        # 残差层
        self.res = nn.Sequential(*[ResBlock(128) for _ in range(5)])
        # 上采样
        self.up1 = nn.Sequential(UpsampleConvLayer(128, 64, kernel_size=3, stride=1, upsample=2), nn.InstanceNorm2d(64), nn.ReLU(True))
        self.up2 = nn.Sequential(UpsampleConvLayer(64, 32, kernel_size=3, stride=1, upsample=2), nn.InstanceNorm2d(32), nn.ReLU(True))
        # 输出层
        self.out_layer = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(32, 3, 9, stride=1), nn.Sigmoid())

    def forward(self, x):
        h, w = x.shape[2], x.shape[3]
        
        x = self.conv1(x)
        x = self.down1(x)
        x = self.down2(x)
        x = self.res(x)
        x = self.up1(x)
        x = self.up2(x)
        out = self.out_layer(x)
        
        # 尺寸对齐
        if out.shape[2] != h or out.shape[3] != w:
            out = F.interpolate(out, size=(h, w), mode='bilinear', align_corners=False)
            
        return out