
import torch

def gram_matrix(y):
    """
    计算 Gram 矩阵，用于衡量风格特征。
    """
    (b, ch, h, w) = y.size()
    features = y.view(b, ch, w * h)
    features_t = features.transpose(1, 2)
    gram = features.bmm(features_t) / (ch * h * w)
    return gram

def normalize_batch(batch):
    """
    对输入 batch 进行 ImageNet 统计量的归一化。
    注意：输入 batch 的范围应该是 [0, 1]。
    """
    # ImageNet 的均值和方差
    mean = batch.new_tensor([0.485, 0.456, 0.406]).view(-1, 1, 1)
    std = batch.new_tensor([0.229, 0.224, 0.225]).view(-1, 1, 1)
    return (batch - mean) / std