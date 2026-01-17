import torch
import torch.optim as optim
from utils.image_io import load_image, save_image
from models.vgg import VGG19Encoder
from losses.layers import ContentLoss, StyleLoss, LaplacianLoss
import argparse

def run_lapstyle(content_path, style_path, output_path, steps=300, style_weight=10.0, lap_weight=100.0, size=None, device='cuda'):
    print(f"[LapStyle] 启动... 设备: {device} | Style Weight: {style_weight} | Lap Weight: {lap_weight}")
    if size is None:
        print("注意: 未指定 size，将使用原图尺寸。如果图片过大可能会导致显存溢出 (OOM)。")
    
    # 1. 准备数据
    try:
        content_img = load_image(content_path, size=size, device=device)
        
        # 为了匹配内容图的尺度，我们获取内容图的尺寸
        c_h, c_w = content_img.shape[-2:]
        # 风格图通常不需要严格一致，但为了特征提取的稳定性，Resize 到相同尺寸往往效果更好
        # 或者也可以保持风格图原尺寸 (如果显存允许)
        # 这里选择 Resize 到和内容图一样大，便于处理
        style_img = load_image(style_path, size=(c_h, c_w), device=device)
    except Exception as e:
        print(f"读取图片失败: {e}")
        return

    # 直接用 Content 图作为优化的起点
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
    
    # --- LapStyle 核心: 拉普拉斯损失 ---
    # 计算 Content 图的拉普拉斯特征作为目标
    # 注意：LaplacianLoss 需要在 forward 时计算 input 和 target 的差异
    lap_loss_fn = LaplacianLoss(device)
    
    # 4. 优化器配置
    optimizer = optim.LBFGS([input_img]) 

    print("开始迭代优化...")
    run = [0]
    while run[0] <= steps:
        def closure():
            optimizer.zero_grad()
            input_img.data.clamp_(0, 1) 
            
            features = vgg(input_img)
            
            # Content Loss
            c_loss = content_loss_layer(features['conv4_2'])
            
            # Style Loss
            s_loss = 0
            for i, layer in enumerate(['conv1_1', 'conv2_1', 'conv3_1', 'conv4_1', 'conv5_1']):
                s_loss += style_loss_layers[i](features[layer])
            
            # Laplacian Loss (Input vs Content)
            # 目标是保持输入图像的边缘/纹理结构与内容图一致，防止过度扭曲
            l_loss = lap_loss_fn(input_img, content_img)

            # 总 Loss
            total_loss = c_loss * 1.0 + s_loss * style_weight + l_loss * lap_weight
            
            total_loss.backward()
            
            run[0] += 1
            if run[0] % 50 == 0:
                print(f"Step {run[0]}: Style: {s_loss.item():.4f} Content: {c_loss.item():.4f} Lap: {l_loss.item():.4f}")
            return total_loss
        
        optimizer.step(closure)
    
    # 5. 保存结果
    input_img.data.clamp_(0, 1)
    save_image(input_img, output_path)
