import base64
import os
from typing import Optional

def base64_to_image(base64_string: str, output_path: str) -> None:
    """
    将 Base64 字符串解码为图片并保存。

    :param base64_string: Base64 编码的图片字符串
    :param output_path: 输出图片的路径（如 'output.png'）
    """
    # 去除可能的 Data URL 前缀，例如：data:image/png;base64,
    if ',' in base64_string:
        base64_string = base64_string.split(',', 1)[1]

    try:
        # 解码 Base64 数据
        image_data = base64.b64decode(base64_string, validate=True)
    except Exception as e:
        raise ValueError(f"Base64 解码失败: {e}")

    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)

    # 写入二进制图片数据
    with open(output_path, 'wb') as f:
        f.write(image_data)

    print(f"✅ 图片已成功保存至: {output_path}")


# 示例使用
if __name__ == "__main__":
    # 示例 Base64（你可以替换为你的实际 base64 字符串）
    # 注意：这里使用一个极简的 1x1 像素透明 PNG 作为示例
    sample_base64 = input("请输入 Base64 字符串：")

    # 指定输出路径
    output_file = "output.png"

    # 执行转换
    base64_to_image(sample_base64, output_file)