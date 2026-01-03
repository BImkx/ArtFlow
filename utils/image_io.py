# utils/image_io.py
import torch
from torchvision import transforms
from PIL import Image

# 仅保留 ToTensor，去掉 Normalize
def get_transform(image_size):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(), 
        # transforms.Normalize ... <--- 删掉这一行！
    ])

def load_image(path, size=512, device='cpu'):
    image = Image.open(path).convert('RGB')
    transform = get_transform(size)
    # 增加 batch 维度: (1, 3, H, W)
    image = transform(image).unsqueeze(0).to(device)
    return image

def save_image(tensor, path):
    # 输入已经是 0-1 范围，直接转换即可
    t = tensor.clone().detach().cpu().squeeze(0)
    t.clamp_(0, 1) # 确保不越界
    
    # 转换回 PIL 并保存
    transforms.ToPILImage()(t).save(path)
    print(f"图像已保存至: {path}")