import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_transform():
    """
    获取图像预处理变换管道

    :param image_size: 目标图像尺寸 (height, width)
    :return: Albumentations 变换管道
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


# 读取图片
image_path = "pca.jpg"  # 替换为您的图片路径
image = cv2.imread(image_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # 转换为RGB格式

# 定义目标尺寸
target_size = (224, 224)  # (height, width)

# 获取变换管道
transform = get_transform()

# 应用变换
transformed = transform(image=image)
transformed_image = transformed["image"]


# 将张量转换回numpy数组用于保存
def tensor_to_image(tensor):
    """
    将PyTorch张量转换回numpy图像
    """
    # 将张量从GPU移动到CPU（如果有的话）
    tensor = tensor.cpu()

    # 反归一化
    mean = np.array([0.45, 0.5, 0.5])
    std = np.array([0.5, 0.33, 0.33])
    tensor = tensor * std[:, None, None] + mean[:, None, None]

    # 转换为numpy数组并调整维度顺序
    image = tensor.numpy().transpose(1, 2, 0)

    # 确保值在0-1范围内
    image = np.clip(image, 0, 1)

    # 转换为0-255范围的uint8格式
    image = (image * 255).astype(np.uint8)

    # 转换回BGR格式用于OpenCV保存
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    return image


# 获取处理后的图像
processed_image = tensor_to_image(transformed_image)

# 保存处理后的图片
output_path = "p.png"
cv2.imwrite(output_path, processed_image)

print(f"处理后的图片已保存到: {output_path}")
print(f"原始图片尺寸: {image.shape}")
print(f"处理后图片尺寸: {processed_image.shape}")