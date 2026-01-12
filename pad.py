import numpy as np
from PIL import Image
def get_new_data(img):
    """

    :param img: Image类型，输入特征图
    :param label: Image类型，单通道
    :return:
    """
    img_arr = np.array(img)
    max_size = max(img.size)
    img_arr = np.pad(img_arr, ((0, max_size - img_arr.shape[0]), (0, max_size - img_arr.shape[1]), (0, 0)),
                     'reflect')

    return img_arr

if __name__ == '__main__':

    img = Image.open('5.jpg')
    img_arr = get_new_data(img)
    pad_image = Image.fromarray(img_arr)
    pad_image.save('5_pad.jpg')