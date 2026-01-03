# models/lapstyle_net.py
import torch.nn as nn

class ResBlock(nn.Module):
    # 标准残差块
    def __init__(self, in_channels):
        super(ResBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, in_channels, 3),
            nn.InstanceNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, in_channels, 3),
            nn.InstanceNorm2d(in_channels)
        )
    def forward(self, x):
        return x + self.conv(x)

class DraftingNet(nn.Module):
    # 这是一个简单的 Encoder-Decoder 结构
    def __init__(self):
        super(DraftingNet, self).__init__()
        # 编码器
        self.encoder = nn.Sequential(
            nn.ReflectionPad2d(3), nn.Conv2d(3, 64, 7), nn.InstanceNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.InstanceNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.InstanceNorm2d(256), nn.ReLU(inplace=True)
        )
        # 残差层
        self.res_blocks = nn.Sequential(*[ResBlock(256) for _ in range(8)])
        # 解码器
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(128), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(64), nn.ReLU(inplace=True),
            nn.ReflectionPad2d(3), nn.Conv2d(64, 3, 7), nn.Tanh() # 输出归一化到 -1~1
        )

    def forward(self, x):
        features = self.encoder(x)
        features = self.res_blocks(features)
        return self.decoder(features)