import os
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from PIL import Image
import numpy as np
import torchvision.transforms as transforms

# 获取项目根目录 (FedDA/)
BASE_DIR = Path(__file__).parent.parent.parent


class SegmentationDataset(Dataset):
    def __init__(
        self,
        img_dir,
        mask_dir,
        img_size=(512, 512),
        num_classes=5,
        train=True,
        normalize=True,
    ):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.num_classes = num_classes
        self.train = train

        self.images = os.listdir(img_dir)
        self.masks = os.listdir(mask_dir)

        assert len(self.images) == len(self.masks), "Error"

        self.transform = self._get_transform(normalize)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.masks[idx])

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        image = self.transform(image)
        mask = self._process_mask(mask)

        return image, mask

    def _get_transform(self, normalize):
        transforms_list = [transforms.Resize(self.img_size), transforms.ToTensor()]

        if normalize:
            transforms_list.append(
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                )
            )

        if self.train:
            transforms_list = [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(15),
                *transforms_list,
            ]

        return transforms.Compose(transforms_list)

    def _process_mask(self, mask):

        mask = mask.resize(self.img_size, resample=Image.NEAREST)

        mask = np.array(mask, dtype=np.long)

        mask = torch.from_numpy(mask)
        return mask

def load_data_fed_chaos(
    client0_dir=None,
    client1_dir=None,   
    img_size=(512, 512),
    num_classes=5,
    normalize=True,
):
    """
    加载 data5.py 生成的联邦学习 CHAOS 数据集
    数据结构:
        data/fed_chaos/client{0,1}/{train,test}/{images,masks}/
    client0: CT 模态
    client1: MR 模态
    
    参数:
        client0_dir: Client 0 数据目录，默认为项目根目录/data/fed_chaos/client0
        client1_dir: Client 1 数据目录，默认为项目根目录/data/fed_chaos/client1
    """
    # 使用默认路径（相对于项目根目录）
    if client0_dir is None:
        client0_dir = BASE_DIR / "data" / "fed_chaos" / "client0"
    if client1_dir is None:
        client1_dir = BASE_DIR / "data" / "fed_chaos" / "client1"
    
    # 转换为字符串路径
    client0_dir = str(client0_dir)
    client1_dir = str(client1_dir)
    # Client 0: CT
    dataset_0_train = SegmentationDataset(
        img_dir=os.path.join(client0_dir, "train", "images"),
        mask_dir=os.path.join(client0_dir, "train", "masks"),
        img_size=img_size,
        num_classes=num_classes,
        train=True,
        normalize=normalize,
    )

    dataset_0_test = SegmentationDataset(
        img_dir=os.path.join(client0_dir, "test", "images"),
        mask_dir=os.path.join(client0_dir, "test", "masks"),
        img_size=img_size,
        num_classes=num_classes,
        train=False,
        normalize=normalize,
    )

    # Client 1: MR
    dataset_1_train = SegmentationDataset(
        img_dir=os.path.join(client1_dir, "train", "images"),
        mask_dir=os.path.join(client1_dir, "train", "masks"),
        img_size=img_size,
        num_classes=num_classes,
        train=True,
        normalize=normalize,
    )

    dataset_1_test = SegmentationDataset(
        img_dir=os.path.join(client1_dir, "test", "images"),
        mask_dir=os.path.join(client1_dir, "test", "masks"),
        img_size=img_size,
        num_classes=num_classes,
        train=False,
        normalize=normalize,
    )

    # Create data loaders
    train_loader_0 = DataLoader(
        dataset_0_train,
        batch_size=4,
        shuffle=True,
        pin_memory=True,
        num_workers=4,
    )

    train_loader_1 = DataLoader(
        dataset_1_train,
        batch_size=4,
        shuffle=True,
        pin_memory=True,
        num_workers=4,
    )

    # Combined test set
    test_dataset = ConcatDataset([dataset_0_test, dataset_1_test])
    test_loader = DataLoader(
        test_dataset,
        batch_size=16,
        shuffle=False,
        pin_memory=True,
        num_workers=4,
    )

    return [train_loader_0, train_loader_1], test_loader


def load_data_cs_4(
    img_dir_1="data/chaos_synapse_4/chaos_1/images",
    mask_dir_1="data/chaos_synapse_4/chaos_1/masks",
    img_dir_2="data/chaos_synapse_4/synapse_1/images",
    mask_dir_2="data/chaos_synapse_4/synapse_1/masks",
    img_dir_3="data/chaos_synapse_4/chaos_2/images",
    mask_dir_3="data/chaos_synapse_4/chaos_2/masks",
    img_dir_4="data/chaos_synapse_4/synapse_2/images",
    mask_dir_4="data/chaos_synapse_4/synapse_2/masks",
    img_dir_test_1="data/chaos_synapse_4/chaos_1/test/images",
    mask_dir_test_1="data/chaos_synapse_4/chaos_1/test/masks",
    img_dir_test_2="data/chaos_synapse_4/synapse_1/test/images",
    mask_dir_test_2="data/chaos_synapse_4/synapse_1/test/masks",
    img_size=(512, 512),
    num_classes=5,
    normalize=True,
    train_split=1,
    random_state=42,
    is_train=True,
    dataset="fed",
):

    dataset_1 = SegmentationDataset(
        img_dir=img_dir_1,
        mask_dir=mask_dir_1,
        img_size=img_size,
        num_classes=num_classes,
    )

    dataset_2 = SegmentationDataset(
        img_dir=img_dir_2,
        mask_dir=mask_dir_2,
        img_size=img_size,
        num_classes=num_classes,
    )

    dataset_3 = SegmentationDataset(
        img_dir=img_dir_3,
        mask_dir=mask_dir_3,
        img_size=img_size,
        num_classes=num_classes,
    )

    dataset_4 = SegmentationDataset(
        img_dir=img_dir_4,
        mask_dir=mask_dir_4,
        img_size=img_size,
        num_classes=num_classes,
    )

    dataset_1_test = SegmentationDataset(
        img_dir=img_dir_test_1,
        mask_dir=mask_dir_test_1,
        img_size=img_size,
        num_classes=num_classes,
        train=False,
    )

    dataset_2_test = SegmentationDataset(
        img_dir=img_dir_test_2,
        mask_dir=mask_dir_test_2,
        img_size=img_size,
        num_classes=num_classes,
        train=False,
    )

    train_loader_1 = DataLoader(
        dataset_1, batch_size=4, shuffle=True, pin_memory=True, num_workers=4
    )

    train_loader_1_part2 = DataLoader(
        dataset_2, batch_size=4, shuffle=True, pin_memory=True, num_workers=4
    )

    train_loader_2_part1 = DataLoader(
        dataset_3, batch_size=4, shuffle=True, pin_memory=True, num_workers=4
    )

    train_loader_2_part2 = DataLoader(
        dataset_4, batch_size=4, shuffle=True, pin_memory=True, num_workers=4
    )

    test_loader_1 = DataLoader(
        dataset_1_test, batch_size=16, shuffle=False, pin_memory=True, num_workers=4
    )

    test_loader_2 = DataLoader(
        dataset_2_test, batch_size=16, shuffle=False, pin_memory=True, num_workers=4
    )

    test_dataset_1_2 = ConcatDataset([dataset_1_test, dataset_2_test])
    test_loader_1_2 = DataLoader(
        test_dataset_1_2, batch_size=16, shuffle=False, pin_memory=True, num_workers=4
    )

    if dataset == "fed":
        return [
            train_loader_1,
            train_loader_1_part2,
            train_loader_2_part1,
            train_loader_2_part2,
        ], test_loader_1_2
    elif dataset == "group1":
        return [train_loader_1, train_loader_2_part1], test_loader_1_2
    elif dataset == "group2":
        return [train_loader_1_part2, train_loader_2_part2], test_loader_1_2
    elif dataset == "dataset1_part1":
        return train_loader_1, test_loader_1
    elif dataset == "dataset1_part2":
        return train_loader_1_part2, test_loader_1
    elif dataset == "dataset2_part1":
        return train_loader_2_part1, test_loader_2
    elif dataset == "dataset2_part2":
        return train_loader_2_part2, test_loader_2
