import argparse
import torch
import os
import sys

# 引入我们的功能模块
from run_gatys import run_gatys
from run_lapstyle import run_lapstyle
from train_lapstyle import train_lapstyle, run_inference

# === 配置默认目录 ===
# 这样设计后，你只需要把图片扔进这两个文件夹，
# 命令行里就只用输文件名，不用输长长的路径了。
DEFAULT_CONTENT_DIR = os.path.join("src", "content")
DEFAULT_STYLE_DIR = os.path.join("src", "style")
DEFAULT_OUTPUT_DIR = "output"

def resolve_path(filename, default_folder):
    """
    智能路径解析函数：
    1. 如果用户输入的是完整路径（如 C:/images/a.jpg），直接使用。
    2. 如果用户只输入了文件名（如 a.jpg），则去默认文件夹里找。
    """
    if not filename:
        return None
        
    # 情况1: 用户输入的文件就在当前目录下，或者输入的是绝对路径
    if os.path.exists(filename):
        return filename
    
    # 情况2: 拼接默认目录再找
    joined_path = os.path.join(default_folder, filename)
    if os.path.exists(joined_path):
        return joined_path
        
    # 情况3: 都找不到，报错
    print(f"错误: 找不到文件 '{filename}'")
    print(f"  - 已尝试直接路径: {os.path.abspath(filename)}")
    print(f"  - 已尝试默认目录: {os.path.abspath(joined_path)}")
    return None

def main():
    parser = argparse.ArgumentParser(description="风格迁移项目")
    
    # 模式选择
    parser.add_argument('mode', choices=['gatys', 'lapstyle', 'train_lap', 'eval_lap'], help="运行模式")
    
    # === 这里是你可以“硬编码”修改默认值的地方 ===
    # 如果你不想每次都在命令行打字，就在 default='...' 里写死你的图片名
    parser.add_argument('--content', type=str, default='scenery.jpg', help="内容图片文件名 或 完整路径")
    parser.add_argument('--style', type=str, default='starry_night.jpg', help="风格图片文件名 或 完整路径")
    
    parser.add_argument('--output', type=str, default='result.jpg', help="输出文件名")
    parser.add_argument('--content_dir', type=str, default=DEFAULT_CONTENT_DIR, help="训练用的数据集目录")
    parser.add_argument('--model_path', type=str, default='style_net.pth', help="模型保存/加载路径")
    parser.add_argument('--style_weight', type=float, default=1000.0, help="风格权重")
    parser.add_argument('--lap_weight', type=float, default=10.0, help="Lapstyle 拉普拉斯权重")
    parser.add_argument('--steps', type=int, default=250, help="迭代步数")
    parser.add_argument('--size', type=int, default=None, help="图片最大边长 (不填则为原图)")
    
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 确保输出目录存在
    if not os.path.exists(DEFAULT_OUTPUT_DIR):
        os.makedirs(DEFAULT_OUTPUT_DIR)
    
    # 处理输出路径：如果没有指定文件夹，默认放到 output/ 下
    output_path = args.output
    if os.path.dirname(output_path) == "":
        output_path = os.path.join(DEFAULT_OUTPUT_DIR, args.output)

    # 如果 args.size 是 0 或者 负数，也视为 None
    size = args.size if (args.size is not None and args.size > 0) else None

    if args.mode == 'gatys':
        # 智能解析路径
        c_path = resolve_path(args.content, DEFAULT_CONTENT_DIR)
        s_path = resolve_path(args.style, DEFAULT_STYLE_DIR)
        
        if c_path and s_path:
            run_gatys(c_path, s_path, output_path, steps=args.steps, style_weight=args.style_weight, size=size, device=device)
        else:
            print("程序因找不到输入文件而终止。")
    
    elif args.mode == 'lapstyle':
        c_path = resolve_path(args.content, DEFAULT_CONTENT_DIR)
        s_path = resolve_path(args.style, DEFAULT_STYLE_DIR)
        
        if c_path and s_path:
            run_lapstyle(
                c_path, 
                s_path, 
                output_path, 
                steps=args.steps, 
                style_weight=args.style_weight, 
                lap_weight=args.lap_weight,
                size=size,
                device=device
            )
        else:
            print("程序因找不到输入文件而终止。")
            
    elif args.mode == 'train_lap':
        # 训练模式通常直接指定文件夹，不做文件名解析
        if not os.path.exists(args.content_dir):
            print(f"错误: 找不到数据集目录 {args.content_dir}")
            return
        
        s_path = resolve_path(args.style, DEFAULT_STYLE_DIR)
        if s_path:
            train_lapstyle(args.content_dir, s_path, args.model_path, device=device)
        
    elif args.mode == 'eval_lap':
        c_path = resolve_path(args.content, DEFAULT_CONTENT_DIR)
        if c_path:
            run_inference(c_path, args.model_path, output_path, device=device)

if __name__ == "__main__":
    main()