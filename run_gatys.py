import torch
import torch.optim as optim
# 关键修复：确保正确导入了 utils 中的函数
from utils.image_io import load_image, save_image
from models.vgg import VGG19Encoder
from losses.layers import ContentLoss, StyleLoss

import argparse

def run_gatys(content_path, style_path, output_path, steps=300, style_weight=10.0, size=None, device='cuda'):
    print(f"[Gatys] 启动... 设备: {device} | Style Weight: {style_weight}")
    if size is None:
        print("注意: 未指定 size，将使用原图尺寸。")
    
    # 1. 准备数据 (0-1 范围)
    # size=None 表示使用原图大小
    try:
        content_img = load_image(content_path, size=size, device=device)
        # 风格图 resize 到和内容图一致 (或者也可以固定大小，但一致通常较好)
        c_h, c_w = content_img.shape[-2:]
        style_img = load_image(style_path, size=(c_h, c_w), device=device)
    except Exception as e:
        print(f"读取图片失败: {e}")
        return

    # 直接用 Content 图作为优化的起点 (比随机噪声收敛更快)
    input_img = content_img.clone().requires_grad_(True)
    
    # 2. 准备模型
    vgg = VGG19Encoder(device)
    
    print("正在计算目标特征...")
    content_features = vgg(content_img)
    style_features = vgg(style_img)
    
    # 3. 定义 Loss 目标
    content_loss_layer = ContentLoss(content_features['conv4_2'])
    # 定义多个风格层的 Loss
    style_loss_layers = [StyleLoss(style_features[layer]) for layer in ['conv1_1', 'conv2_1', 'conv3_1', 'conv4_1', 'conv5_1']]
    
    # 4. 优化器配置
    # LBFGS 是一种拟牛顿法，非常适合这种确定性的优化问题
    optimizer = optim.LBFGS([input_img]) 

    print("开始迭代优化...")
    run = [0]
    while run[0] <= steps:
        def closure():
            optimizer.zero_grad()
            # 限制像素范围在 [0, 1] 之间，防止颜色溢出
            input_img.data.clamp_(0, 1) 
            
            features = vgg(input_img)
            
            # 计算 Content Loss
            c_loss = content_loss_layer(features['conv4_2'])
            
            # 计算 Style Loss (所有层求和)
            s_loss = 0
            for i, layer in enumerate(['conv1_1', 'conv2_1', 'conv3_1', 'conv4_1', 'conv5_1']):
                s_loss += style_loss_layers[i](features[layer])
            
            # 权重配置: 风格权重通常需要远大于内容权重
            total_loss = c_loss * 1 + s_loss * style_weight
            
            total_loss.backward()
            
            run[0] += 1
            if run[0] % 50 == 0:
                print(f"Step {run[0]}: Style Loss: {s_loss.item():.4f} Content Loss: {c_loss.item():.4f}")
            return total_loss
        
        optimizer.step(closure)
    
    # 5. 保存结果
    input_img.data.clamp_(0, 1)
    save_image(input_img, output_path)

