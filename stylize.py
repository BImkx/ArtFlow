import torch
import time
import os
import platform
from net import TransformerNet
from image_io import load_image, save_image

def stylize(content_path, model_path, output_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. 加载图像与模型
    content_tensor = load_image(content_path, max_size=1024, device=device)
    model = TransformerNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 2. 推理并计时
    print(f"开始渲染: {content_path}...")
    start_time = time.time()
    
    with torch.no_grad():
        output = model(content_tensor)
        # 确保在计时结束前同步 GPU 操作
        if device.type == 'cuda':
            torch.cuda.synchronize()
            
    end_time = time.time()
    
    # 3. 保存结果
    save_image(output[0], output_path)
    print(f"渲染完成！耗时: {end_time - start_time:.4f} 秒")


if __name__ == "__main__":
    CONFIG = {
        "content1": "src/content/streets.jpg",
        "model": "checkpoints/rain_c=100000.0_s=20000000000.0_epoch_2.pth",
        "output1": "output/streets_res_rain.jpg"
    }

    os.makedirs(os.path.dirname(CONFIG["output1"]), exist_ok=True)
    stylize(CONFIG["content1"], CONFIG["model"], CONFIG["output1"])