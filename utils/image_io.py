# utils/image_io.py
import torch
from torchvision import transforms
from PIL import Image

# 仅保留 ToTensor，去掉 Normalize
def get_transform(image_size):
    # 如果 image_size 是 None，则不缩放，保留原图大小
    if image_size is None:
        return transforms.Compose([
            transforms.ToTensor(),
        ])
    
    # 如果 image_size 是 int，Resize(int) 会保持长宽比，将短边缩放到该尺寸
    # 但为了防止长边过长爆显存，这里我们用更稳妥的策略：
    # 如果传入的是 tuple (h, w)，则强制缩放；如果是 int，则按短边缩放
    return transforms.Compose([
        transforms.Resize(image_size), 
        transforms.ToTensor(), 
    ])

def load_image(path, size=512, device='cpu'):
    image = Image.open(path).convert('RGB')
    
    # 如果指定了 size，可以做更细致的控制
    # 例如：如果 size 是数字，我们认为它是“最大边长限制”
    if isinstance(size, int):
        w, h = image.size
        if max(w, h) > size:
            # 保持长宽比缩放，使长边 = size
            scale = size / max(w, h)
            new_w, new_h = int(w * scale), int(h * scale)
            # Resize 接收 (h, w) 或者 int
            # transforms.Resize((h, w)) 是强制尺寸
            image = transforms.Resize((new_h, new_w))(image)
        # 如果原图比 size 小，是否放大？Gatys 通常不需要强制放大，除非太小
        # 这里我们选择：如果不超限，就保持原图大小
        transform = transforms.Compose([transforms.ToTensor()])
    else:
        # 如果 size 是 (h, w) 或者 None
        transform = get_transform(size)

    # 增加 batch 维度: (1, 3, H, W)
    # 注意：ToTensor 会自动把 PIL Image 转为 Tensor
    if isinstance(image, Image.Image):
        image = transform(image).unsqueeze(0).to(device)
    else:
        # 已经被手动 Resize 过的 Image 对象
        image = transforms.ToTensor()(image).unsqueeze(0).to(device)
        
    return image

def save_image(tensor, path):
    # 输入已经是 0-1 范围，直接转换即可
    t = tensor.clone().detach().cpu().squeeze(0)
    t.clamp_(0, 1) # 确保不越界
    
    # 转换回 PIL 并保存
    transforms.ToPILImage()(t).save(path)
    print(f"图像已保存至: {path}")