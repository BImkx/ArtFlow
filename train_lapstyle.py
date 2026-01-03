# train_lapstyle.py
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from models.net import TransformerNet
from models.vgg import VGG19Encoder
from losses.layers import ContentLoss, StyleLoss, LaplacianLoss
from utils.image_io import load_image, save_image

def train_lapstyle(content_dir, style_path, save_model_path, epochs=2, device='cuda'):
    print(f"[LapStyle] 开始训练... 风格目标: {style_path}")
    
    # 1. 数据集 (使用本地 COCO 或 风景文件夹)
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    # 假设 datasets/content 下有子文件夹 (如 images/)
    dataset = datasets.ImageFolder(content_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    # 2. 模型与优化器
    net = TransformerNet().to(device)
    optimizer = optim.Adam(net.parameters(), lr=1e-3)
    vgg = VGG19Encoder(device)
    
    # 3. 准备目标风格特征
    style_img = load_image(style_path, size=256, device=device)
    style_features = vgg(style_img)
    style_targets = {k: StyleLoss(v).target for k, v in style_features.items() if k != 'conv4_2'}
    
    # 4. 初始化 Laplacian Loss
    lap_loss_fn = LaplacianLoss(device)

    # 5. 训练循环
    for epoch in range(epochs):
        for i, (content_images, _) in enumerate(dataloader):
            content_images = content_images.to(device)
            optimizer.zero_grad()
            
            # Forward
            generated = net(content_images)
            
            # Extract Features
            gen_features = vgg(generated)
            con_features = vgg(content_images)
            
            # Calculate Losses
            # A. Content Loss
            L_content = torch.nn.functional.mse_loss(gen_features['conv4_2'], con_features['conv4_2'])
            
            # B. Style Loss
            L_style = 0
            for layer in ['conv1_1', 'conv2_1', 'conv3_1', 'conv5_1']:
                G = losses.layers.gram_matrix(gen_features[layer])
                L_style += torch.nn.functional.mse_loss(G, style_targets[layer])
            
            # C. Laplacian Loss (LapStyle 核心贡献: 强化高频细节)
            # 注意: 计算 LapLoss 最好在未归一化的原图域，这里简化处理
            L_lap = lap_loss_fn(generated, style_img.expand_as(generated))
            
            # 总损失
            loss = L_content * 1.0 + L_style * 1e5 + L_lap * 1000
            
            loss.backward()
            optimizer.step()
            
            if i % 100 == 0:
                print(f"Epoch {epoch} [{i}/{len(dataloader)}] Total: {loss.item():.2f}")
    
    torch.save(net.state_dict(), save_model_path)
    print(f"模型已保存至 {save_model_path}")

# 一个简单的推理函数供 main 调用
def run_inference(content_path, model_path, output_path, device='cuda'):
    net = TransformerNet().to(device)
    net.load_state_dict(torch.load(model_path))
    img = load_image(content_path, size=512, device=device)
    with torch.no_grad():
        out = net(img)
    save_image(out, output_path)