# now/train.py
import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch.nn.functional as F

from net import TransformerNet
from vgg16 import VGG16
from image_io import load_image
import utils  

# === 核心超参数
CONTENT_WEIGHT = 1e5       
STYLE_WEIGHT = 2e10        
TV_WEIGHT = 1e-6          # 平滑项权重

EPOCHS = 2
BATCH_SIZE = 4
LEARNING_RATE = 1e-3

TRAIN_SIZE = 256           # 训练尺寸
STYLE_SIZE = 512           # 风格图像尺寸

DATASET_PATH = "./photos"          
STYLE_IMAGE_PATH = "src/style/mosaic.jpg" 
SAVE_MODEL_DIR = "checkpoints" 

# 风格层的贡献比例
STYLE_LAYER_WEIGHTS = {
    'relu1_2': 0.8,  
    'relu2_2': 0.8,
    'relu3_3': 1.0,  
    'relu4_3': 3.0   
}

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== 启动风格迁移训练 === Device: {device}")
    
    if not os.path.exists(DATASET_PATH):
        print(f"错误: 找不到数据集路径 {DATASET_PATH}")
        return
    if not os.path.exists(SAVE_MODEL_DIR):
        os.makedirs(SAVE_MODEL_DIR)

    # 数据准备
    transform = transforms.Compose([
        transforms.Resize(int(TRAIN_SIZE * 1.15)), 
        transforms.RandomCrop(TRAIN_SIZE),
        transforms.ToTensor()
    ])
    
    train_dataset = datasets.ImageFolder(DATASET_PATH, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    # 网络初始化
    transformer = TransformerNet().to(device)
    optimizer = optim.Adam(transformer.parameters(), lr=LEARNING_RATE)
    mse_loss = torch.nn.MSELoss()
    
    # 使用 VGG16 提取特征
    vgg = VGG16(requires_grad=False).to(device)
    
    # 计算风格目标 (Gram Matrix)
    # load_image 返回 [0, 1] 范围的 Tensor
    style_img = load_image(STYLE_IMAGE_PATH, shape=(STYLE_SIZE, STYLE_SIZE), device=device)
    
    # VGG 输入前必须归一化
    style_batch = style_img.repeat(BATCH_SIZE, 1, 1, 1)
    style_features = vgg(utils.normalize_batch(style_batch))
    
    style_gram_targets = [utils.gram_matrix(y).detach() for y in style_features]

    # 循环
    print("开始训练...")
    for epoch in range(EPOCHS):
        transformer.train()
        
        for batch_id, (x, _) in enumerate(train_loader):
            n_batch = len(x)
            x = x.to(device)
            optimizer.zero_grad()

            # 生成风格化图像
            y = transformer(x)

            # 在计算 Loss 前对输出和原图进行 ImageNet 归一化
            y_norm = utils.normalize_batch(y)
            x_norm = utils.normalize_batch(x)

            features_y = vgg(y_norm)
            features_x = vgg(x_norm)

            # --- Content Loss ---
            content_loss = CONTENT_WEIGHT * mse_loss(features_y.relu2_2, features_x.relu2_2)

            # --- Style Loss ---
            style_loss = 0.
            # 累加 relu1_2 到 relu4_3 的风格损失
            for i, (ft_y, gm_s) in enumerate(zip(features_y, style_gram_targets)):
                gm_y = utils.gram_matrix(ft_y)
                # 获取对应层的权重
                layer_name = list(STYLE_LAYER_WEIGHTS.keys())[i]
                weight = STYLE_LAYER_WEIGHTS[layer_name]
                style_loss += weight * mse_loss(gm_y, gm_s[:n_batch, :, :])
            
            style_loss *= STYLE_WEIGHT

            # TV Loss 
            # 减少该权重能让画面更锐利，但也容易出现噪点
            y_tv = torch.sum(torch.abs(y[:, :, :, :-1] - y[:, :, :, 1:]))
            x_tv = torch.sum(torch.abs(y[:, :, :-1, :] - y[:, :, 1:, :]))
            tv_loss = TV_WEIGHT * (y_tv + x_tv) / (n_batch * 3 * TRAIN_SIZE * TRAIN_SIZE)
            
            total_loss = content_loss + style_loss + tv_loss
            
            total_loss.backward()
            optimizer.step()

            if (batch_id + 1) % 50 == 0:
                print(f"Epoch [{epoch+1}/{EPOCHS}] Batch [{batch_id+1}/{len(train_loader)}] "
                      f"Total: {total_loss.item():.2f} (Style: {style_loss.item():.2f})")

        # 每个 Epoch 保存一次模型
        save_path = os.path.join(SAVE_MODEL_DIR, f"mosaic_c={CONTENT_WEIGHT}_s={STYLE_WEIGHT}_epoch_{epoch+1}.pth")
        torch.save(transformer.state_dict(), save_path)
        print(f"模型保存成功: {save_path}")

    print("训练结束，请使用 stylize.py 测试结果。")

if __name__ == "__main__":
    train()