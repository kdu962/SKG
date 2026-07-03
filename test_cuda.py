import torch


def check_cuda_availability():
    """检查CUDA可用性"""
    print("=" * 50)
    print("CUDA可用性检查")
    print("=" * 50)

    # 检查CUDA是否可用
    cuda_available = torch.cuda.is_available()
    print(f"CUDA可用: {cuda_available}")

    if cuda_available:
        # 获取GPU数量
        gpu_count = torch.cuda.device_count()
        print(f"GPU数量: {gpu_count}")

        # 获取当前设备
        current_device = torch.cuda.current_device()
        print(f"当前设备索引: {current_device}")

        # 获取设备名称
        device_name = torch.cuda.get_device_name(current_device)
        print(f"设备名称: {device_name}")

        # 显示所有可用GPU信息
        print("\n所有可用GPU:")
        for i in range(gpu_count):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")

        # 检查CUDA版本
        cuda_version = torch.version.cuda
        print(f"PyTorch CUDA版本: {cuda_version}")

        # 检查cuDNN版本
        if hasattr(torch.backends, 'cudnn'):
            cudnn_version = torch.backends.cudnn.version()
            print(f"cuDNN版本: {cudnn_version}")

    else:
        print("CUDA不可用，可能的原因:")
        print("1. 没有NVIDIA GPU")
        print("2. 没有安装CUDA驱动")
        print("3. PyTorch没有CUDA支持")
        print("4. 环境变量设置问题")

    print("=" * 50)
    return cuda_available


# 运行检查
if __name__ == "__main__":
    check_cuda_availability()