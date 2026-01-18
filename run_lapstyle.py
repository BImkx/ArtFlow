import torch
import torch.optim as optim
import torch.nn.functional as F
import time
from utils.image_io import load_image, save_image
from models.vgg import VGG19Encoder
from losses.layers import ContentLoss, StyleLoss, LaplacianLoss
import argparse

def _lapstyle_optimize(content_img, style_img, input_img, steps, style_weight, lap_weight, device):
    """
    内部优化函数：执行单次 Lapstyle 优化循环
    """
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
            l_loss = lap_loss_fn(input_img, content_img)

            # 总 Loss
            total_loss = c_loss * 1.0 + s_loss * style_weight + l_loss * lap_weight
            
            total_loss.backward()
            
            run[0] += 1
            if run[0] % 50 == 0:
                print(f"Step {run[0]}: Style: {s_loss.item():.4f} Content: {c_loss.item():.4f} Lap: {l_loss.item():.4f}")
            return total_loss
        
        optimizer.step(closure)
    
    input_img.data.clamp_(0, 1)
    return input_img

def run_lapstyle(content_path, style_path, output_path, steps=300, style_weight=10.0, lap_weight=100.0, size=None, c2f=False, device='cuda'):
    print(f"[LapStyle] 启动... 设备: {device} | Style Weight: {style_weight} | Lap Weight: {lap_weight} | C2F: {c2f}")
    start_time = time.time()

    if size is None:
        print("注意: 未指定 size，将使用原图尺寸。如果图片过大可能会导致显存溢出。")
    
    # 1. 准备数据
    try:
        target_size = size
        
        if c2f:
            print("\n=== Stage 1: Coarse Optimization (512px) ===")
            coarse_size = 512
            
            # 加载低分率图片
            c_img_coarse = load_image(content_path, size=coarse_size, device=device)
            h, w = c_img_coarse.shape[-2:]
            s_img_coarse = load_image(style_path, size=(h, w), device=device)
            
            # 初始化 input
            input_coarse = c_img_coarse.clone().requires_grad_(True)
            
            # 运行优化 (使用原始步数)
            coarse_steps = steps
            res_coarse = _lapstyle_optimize(c_img_coarse, s_img_coarse, input_coarse, coarse_steps, style_weight, lap_weight, device)
            
            print("\n=== Stage 2: Fine Optimization (Original Size) ===")
            # 准备 Stage 2 的数据
            c_img_fine = load_image(content_path, size=target_size, device=device)
            h_fine, w_fine = c_img_fine.shape[-2:]
            s_img_fine = load_image(style_path, size=(h_fine, w_fine), device=device)
            
            # 上采样
            print("Upsampling coarse result...")
            input_fine = F.interpolate(res_coarse, size=(h_fine, w_fine), mode='bilinear', align_corners=False)
            input_fine = input_fine.clone().detach().requires_grad_(True)
            
            # 运行 Stage 2 (减少步数)
            fine_steps = int(steps * 0.5)
            res_final = _lapstyle_optimize(c_img_fine, s_img_fine, input_fine, fine_steps, style_weight, lap_weight, device)
            
        else:
            c_img = load_image(content_path, size=target_size, device=device)
            h, w = c_img.shape[-2:]
            s_img = load_image(style_path, size=(h, w), device=device)
            input_img = c_img.clone().requires_grad_(True)
            
            res_final = _lapstyle_optimize(c_img, s_img, input_img, steps, style_weight, lap_weight, device)
    
        # 5. 保存结果
        save_image(res_final, output_path)

        end_time = time.time()
        elapsed_time = end_time - start_time
        print(f"完成! 总耗时: {elapsed_time:.2f} 秒")

    except Exception as e:
        print(f"运行失败: {e}")
        import traceback
        traceback.print_exc()
        return

if __name__ == "__main__":
    print("错误: 请不要直接运行此脚本。")
    print("请使用主入口 main.py，例如:")
    print("  python main.py lapstyle --content ...")
    exit(1)
