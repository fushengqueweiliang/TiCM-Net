"""
变化检测数据集
"""

import os
from PIL import Image
import numpy as np

from torch.utils import data

from datasets.data_utils import CDDataAugmentation


"""
CD data set with pixel-level labels；
├─image
├─image_post
├─label
└─list
"""
IMG_FOLDER_NAME = "A"
IMG_POST_FOLDER_NAME = 'B'
LIST_FOLDER_NAME = 'list'
ANNOT_FOLDER_NAME = "label"

IGNORE = 255

label_suffix=['.png','.tif'] # jpg for gan dataset, others : png

def load_img_name_list(dataset_path):
    img_name_list = np.loadtxt(dataset_path, dtype=str)
    if img_name_list.ndim == 2:
        return img_name_list[:, 0]
    return img_name_list


def load_image_label_list_from_npy(npy_path, img_name_list):
    cls_labels_dict = np.load(npy_path, allow_pickle=True).item()
    return [cls_labels_dict[img_name] for img_name in img_name_list]


def get_img_post_path(root_dir,img_name):
    return os.path.join(root_dir, IMG_POST_FOLDER_NAME, img_name)


def get_img_path(root_dir, img_name):
    return os.path.join(root_dir, IMG_FOLDER_NAME, img_name)


def get_label_path(root_dir, img_name):
    #return os.path.join(root_dir, ANNOT_FOLDER_NAME, img_name.replace('.jpg', label_suffix))
    """
        生成标签路径，自动匹配支持的后缀（TIFF/PNG）
        1. 先提取图像文件名的前缀（去除原始后缀，如.jpg）
        2. 依次尝试SUPPORTED_LABEL_SUFFIXES中的后缀，返回第一个存在的路径
        """
    # 提取文件名前缀（如将"img1.jpg"转为"img1"）
    img_basename = os.path.splitext(img_name)[0]
    label_dir = os.path.join(root_dir, ANNOT_FOLDER_NAME)

    # 依次尝试支持的标签后缀
    for suffix in label_suffix:
        label_path = os.path.join(label_dir, f"{img_basename}{suffix}")
        if os.path.exists(label_path):
            return label_path

    # 如果所有后缀都不存在，抛出错误
    raise FileNotFoundError(
        f"标签文件不存在！尝试过的路径: {[os.path.join(label_dir, f'{img_basename}{s}') for s in label_suffix]}"
    )



class ImageDataset(data.Dataset):
    """VOCdataloder"""
    def __init__(self, root_dir, split='train', img_size=256, is_train=True,to_tensor=True):
        super(ImageDataset, self).__init__()
        self.root_dir = root_dir
        self.img_size = img_size
        self.split = split  # train | train_aug | val
        # self.list_path = self.root_dir + '/' + LIST_FOLDER_NAME + '/' + self.list + '.txt'
        self.list_path = os.path.join(self.root_dir, LIST_FOLDER_NAME, self.split+'.txt')
        self.img_name_list = load_img_name_list(self.list_path)

        self.A_size = len(self.img_name_list)  # get the size of dataset A
        self.to_tensor = to_tensor
        if is_train:
            self.augm = CDDataAugmentation(
                img_size=self.img_size,
                with_random_hflip=True,
                with_random_vflip=True,
                with_scale_random_crop=True,

                with_random_blur=True,
                with_random_rot=True,
            )
        else:
            self.augm = CDDataAugmentation(
                img_size=self.img_size
            )
    def __getitem__(self, index):
        name = self.img_name_list[index]
        A_path = get_img_path(self.root_dir, self.img_name_list[index % self.A_size])
        B_path = get_img_post_path(self.root_dir, self.img_name_list[index % self.A_size])

        img = np.asarray(Image.open(A_path).convert('RGB'))
        img_B = np.asarray(Image.open(B_path).convert('RGB'))

        # 获取标签路径
        L_path = get_label_path(self.root_dir, self.img_name_list[index % self.A_size])

        # 读取并处理标签（支持TIFF/PNG）
        try:
            label = Image.open(L_path)
            # 处理TIFF可能的多页问题（只取第一页）
            if label.format == 'TIFF' and hasattr(label, 'n_frames') and label.n_frames > 1:
                label.seek(0)

            # 转换为单通道灰度图
            if label.mode not in ['L', 'I', 'F']:  # 'I'为32位整数，'F'为浮点，均为单通道
                label = label.convert('L')  # 转为8位灰度

            label = np.array(label, dtype=np.uint8)

            # 处理高bit深度TIFF
            if label.max() > 255:
                # 归一化到0-255
                label = ((label - label.min()) / (label.max() - label.min()) * 255).astype(np.uint8)

            # 二值化：变化区域为1，背景为0
            label = (label > 0).astype(np.uint8)

            # 确保标签尺寸与图像一致
            if label.shape[:2] != img.shape[:2]:
                print(f"警告：TIFF标签尺寸不匹配 {L_path}！图像{img.shape[:2]} vs 标签{label.shape[:2]}")
                # 使用最近邻插值 resize（保持标签锐利）
                label = Image.fromarray(label).resize((img.shape[1], img.shape[0]), Image.NEAREST)
                label = np.array(label)

        except Exception as e:
            print(f"加载标签失败 {L_path}: {e}")
            label = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)

        # 确保标签是二维数组
        if label.ndim > 2:
            label = label.squeeze()

        [img, img_B], [label] = self.augm.transform([img, img_B],[label], to_tensor=self.to_tensor)

        # 添加通道维度（确保格式为[C, H, W]）
        if label.dim() == 2:
            label = label.unsqueeze(0)
        return {'A': img, 'B': img_B, 'name': name, 'L' : label}

    def __len__(self):
        """Return the total number of images in the dataset."""
        return self.A_size


class CDDataset(ImageDataset):

    def __init__(self, root_dir, img_size, split='train', is_train=True, label_transform=None,
                 to_tensor=True):
        super(CDDataset, self).__init__(root_dir, img_size=img_size, split=split, is_train=is_train,
                                        to_tensor=to_tensor)
        self.label_transform = label_transform

    def __getitem__(self, index):
        name = self.img_name_list[index]
        A_path = get_img_path(self.root_dir, self.img_name_list[index % self.A_size])
        B_path = get_img_post_path(self.root_dir, self.img_name_list[index % self.A_size])
        img = np.asarray(Image.open(A_path).convert('RGB'))
        img_B = np.asarray(Image.open(B_path).convert('RGB'))
        L_path = get_label_path(self.root_dir, self.img_name_list[index % self.A_size])

        # 使用PIL打开标签文件，支持多种格式
        try:
            label = Image.open(L_path)
            # 处理TIFF多页问题
            if label.format == 'TIFF' and hasattr(label, 'n_frames') and label.n_frames > 1:
                label.seek(0)

            # 转换为单通道（TIFF可能为多通道）
            if label.mode not in ['L', 'I', 'F']:
                label = label.convert('L')

            label = np.array(label, dtype=np.uint8)
            # 高bit深度归一化
            if label.max() > 255:
                label = ((label - label.min()) / (label.max() - label.min()) * 255).astype(np.uint8)

            # 二值化
            if self.label_transform == 'norm':
                label = (label > 0).astype(np.uint8)

            # 处理多通道标签
            if label.ndim == 3:
                label = label[:, :, 0]  # 取第一通道

            # 尺寸匹配
            if label.shape[:2] != img.shape[:2]:
                print(f"警告：CDDataset TIFF标签尺寸不匹配 {L_path}")
                label = Image.fromarray(label).resize((img.shape[1], img.shape[0]), Image.NEAREST)
                label = np.array(label)
        except Exception as e:
            print(f"Error loading label from {L_path}: {e}")
            # 如果加载失败，创建一个全零的标签
            label = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)

        # 处理多通道标签（如RGB格式的标签）
        if label.ndim == 3:
            # 如果是RGB格式的标签，通常只需要第一个通道
            if label.shape[2] == 3:
                label = label[:, :, 0]
            # 如果是RGBA格式的标签，同样只需要第一个通道
            elif label.shape[2] == 4:
                label = label[:, :, 0]

        #  二分类中，前景标注为255
        if self.label_transform == 'norm':
            label = (label > 0).astype(np.uint8)

        # 确保标签是二维数组 [H, W]
        if label.ndim > 2:
            label = label.squeeze()
        [img, img_B], [label] = self.augm.transform([img, img_B], [label], to_tensor=self.to_tensor)
        # 确保标签是 [B, 1, H, W] 格式
        if label.dim() == 2:
            label = label.unsqueeze(0)  # 添加通道维度
        return {'name': name, 'A': img, 'B': img_B, 'L': label}

    def _get_label_path(self, root_dir, img_name):
        """尝试获取PNG或TIF格式的标签文件"""
        # 尝试PNG格式
        png_path = os.path.join(root_dir, ANNOT_FOLDER_NAME, img_name.replace('.jpg', '.png'))
        if os.path.exists(png_path):
            return png_path

        # 尝试TIF格式
        tif_path = os.path.join(root_dir, ANNOT_FOLDER_NAME, img_name.replace('.jpg', '.tif'))
        if os.path.exists(tif_path):
            return tif_path

        raise FileNotFoundError(f"Label file not found for {img_name} in {root_dir}")

