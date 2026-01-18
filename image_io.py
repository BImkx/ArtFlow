# utils/image_io.py
import torch
from torchvision import transforms
from PIL import Image

def get_transform(size=None, shape=None):
    """
    根据论文要求构建预处理变换。
    - size: 缩放短边（保持比例）
    - shape: 强制缩放到特定 (H, W)
    """
    transforms_list = []
    
    if shape is not None:
        # 强制缩放到指定高度和宽度
        transforms_list.append(transforms.Resize(shape, interpolation=transforms.InterpolationMode.BICUBIC))
    elif size is not None:
        # 缩放图像，保持原始宽高比
        transforms_list.append(transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC))
        
    transforms_list.append(transforms.ToTensor())
    return transforms.Compose(transforms_list)

def load_image(path, max_size=None, shape=None, device='cpu'):
    """
    加载图像并进行预处理。
    - max_size: 如果设置，则限制图像最长边不超过此像素值
    - shape: 强制对齐的尺寸 (H, W)
    """
    image = Image.open(path).convert('RGB')
    
    # 计算缩放比例
    if shape is None and max_size is not None:
        w, h = image.size
        if max(w, h) > max_size:
            scale = max_size / max(w, h)
            new_w, new_h = int(w * scale), int(h * scale)
            # 更新为确定的 (H, W) 以保证一致性
            shape = (new_h, new_w)

    # 获取变换逻辑
    transform = get_transform(shape=shape)
    
    # 增加 batch 维度: (1, 3, H, W)
    img_tensor = transform(image).unsqueeze(0).to(device)
    return img_tensor

def save_image(tensor, path):
    """
    后处理还原：将张量转换回图像并保存。
    - 输入 tensor 范围应在 [0, 1] 之间
    """
    # 复制并从计算图中分离
    t = tensor.clone().detach().cpu().squeeze(0)
    
    # 【后处理还原】确保像素值在 [0, 1] 范围内 (对应 0-255)
    t.clamp_(0, 1)
    
    # 转换为 PIL 图像并保存
    transforms.ToPILImage()(t).save(path)
    print(f"图像已保存至: {path}")