import os

import albumentations as A
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from albumentations.pytorch import ToTensorV2
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

# 注意：不再需要 ClassifierOutputTarget
from DASPP_ChannelAtte_UNet import DASPP_ChannelAtte_UNet
from Unet import Unet

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# 引入中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']


def get_transform(image_size=(384, 384)):
    """
    获取图像预处理变换管道
    """
    return A.Compose([
        # 预处理模块
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1),  # 对比度增强
        A.MedianBlur(blur_limit=5, p=1),  # 毛发噪声抑制
        A.RandomGamma(gamma_limit=(80, 120), p=1),  # 伽马校正

        # 归一化与格式转换
        A.Normalize(mean=(0.45, 0.5, 0.5), std=(0.5, 0.33, 0.33)),  # 图像归一化
        ToTensorV2()  # 将图像转换为 PyTorch 张量
    ], additional_targets={'mask': 'mask'})  # 定义额外的目标（如掩码）的变换方式


def load_model_weights(model, weight_path):
    """
    加载预训练权重
    """
    try:
        checkpoint = torch.load(weight_path, map_location=device)

        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        elif 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)

        print(f"成功加载模型权重从 {weight_path}")
    except Exception as e:
        print(f"加载权重时出错: {e}")

    return model


class SemanticSegmentationTarget:
    """
    自定义目标类，用于语义分割模型的 Grad-CAM。
    它指定我们关心哪个类别的预测。
    """
    def __init__(self, category):
        """
        :param category: 我们想要可视化的类别索引 (0, 1, 2, ...)
        """
        self.category = category

    def __call__(self, model_output):
        # model_output 的形状可能是 (batch_size, num_classes, H, W) 或 (num_classes, H, W)
        # 也可能是 (H, W) 如果是单通道输出且 batch 维度被移除
        # print(f"model_output shape in target: {model_output.shape}") # 调试用：打印形状

        # 检查张量的维度
        if model_output.dim() == 4:
            # 形状为 (B, C, H, W)
            # 我们只关心指定类别的激活图
            return model_output[:, self.category, :, :].sum()
        elif model_output.dim() == 3:
            # 形状为 (C, H, W) 或 (H, W)
            if model_output.shape[0] == 1 and self.category == 0:
                # 特殊情况：单通道输出 (H, W)，我们只关心这一个通道
                # 或者 (1, H, W)，我们关心索引 0
                return model_output.sum()
            elif model_output.shape[0] > 1 and self.category < model_output.shape[0]:
                # 形状为 (C, H, W)，我们关心第 self.category 个通道
                return model_output[self.category, :, :].sum()
            else:
                # 处理不匹配的情况，例如 category 超出范围
                print(f"Warning: Invalid category {self.category} for output shape {model_output.shape}")
                return model_output.sum() # 作为回退
        else:
            # 其他维度（如 2D (H, W)），直接求和
            # print(f"Warning: Unexpected model_output dimension: {model_output.dim()}")
            return model_output.sum()


def load_and_preprocess_image(img_path, target_size=(384, 384)):
    """
    加载和预处理图像
    """
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"图像文件 {img_path} 不存在")

    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"无法读取图像文件 {img_path}")

    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rgb_img = cv2.resize(rgb_img, target_size)
    rgb_img_float = np.float32(rgb_img) / 255.0

    return rgb_img, rgb_img_float


def apply_grad_cam_to_daspp_unet(model, cam, img_path, category=1):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 加载和预处理图像
    try:
        rgb_img, rgb_img_float = load_and_preprocess_image(img_path, (384, 384))
    except Exception as e:
        print(f"图像加载错误: {e}")
        return None, None

    transform = get_transform()
    transformed = transform(image=rgb_img)
    input_tensor = transformed["image"].unsqueeze(0).to(device)  # Shape: (1, C, H, W)

    # 定义目标：我们关心类别 1 (例如，肿瘤) 的预测。请根据你的任务调整类别索引。
    targets = [SemanticSegmentationTarget(category=category)]

    # 生成 Grad-CAM
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
    grayscale_cam = grayscale_cam[0, :]  # 取出 batch 维度，得到 (H, W)

    # 将热力图叠加到原图上
    visualization = show_cam_on_image(rgb_img_float, grayscale_cam, use_rgb=True)

    # 创建保存路径
    base_filename = os.path.splitext(os.path.basename(img_path))[0]
    save_dir = 'output_images'
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 保存原始图像
    original_save_path = os.path.join(save_dir, f'{base_filename}_original.png')
    cv2.imwrite(original_save_path, cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR))
    print(f"原始图像已保存至: {original_save_path}")

    # 保存纯热力图
    heatmap_uint8 = np.uint8(255 * grayscale_cam)
    heatmap_save_path = os.path.join(save_dir, f'{base_filename}_heatmap.png')
    cv2.imwrite(heatmap_save_path, heatmap_uint8)
    print(f"热力图已保存至: {heatmap_save_path}")

    # 保存叠加结果
    vis_uint8 = np.uint8(255 * visualization)
    vis_bgr = cv2.cvtColor(vis_uint8, cv2.COLOR_RGB2BGR)
    overlay_save_path = os.path.join(save_dir, f'{base_filename}_overlay.png')
    cv2.imwrite(overlay_save_path, vis_bgr)
    print(f"叠加结果已保存至: {overlay_save_path}")

    # 显示结果
    fig, axes = plt.subplots(1, 1, figsize=(5, 5))

    axes.imshow(rgb_img_float)
    # axes.set_title('原图')
    axes.axis('off')

    # axes.imshow(grayscale_cam, cmap='jet')
    # # axes.set_title('Grad-CAM 热力图')
    # axes.axis('off')

    # axes.imshow(visualization)
    # # axes.set_title('叠加结果')
    # axes.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{base_filename}_figure.png'), dpi=300, bbox_inches='tight')
    plt.show()

    return visualization, grayscale_cam


if __name__ == "__main__":
    weight_path = 'weight/end_DASPP_ChannelAtte_Unet_weight.pth'
    img_path = '5_pad.jpg'

    # 加载模型并应用权重
    model = DASPP_ChannelAtte_UNet().to(device)
    load_model_weights(model, weight_path)
    model.eval()

    # 设置目标层
    target_layers = [model.c5]  # 假设 'c5' 是你想要可视化的深层特征层

    # 初始化 Grad-CAM
    cam = GradCAM(model=model, target_layers=target_layers)

    if not os.path.exists(img_path):
        print(f"警告: 图像文件 {img_path} 不存在")
        print("请将您的图像放在正确路径或修改 img_path 变量")
    else:
        # 应用 Grad-CAM 并保存结果
        apply_grad_cam_to_daspp_unet(model, cam, img_path)
