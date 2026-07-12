import os
from torchvision.datasets import ImageFolder
import torchvision.transforms as transforms
from torch.utils.data import ConcatDataset, Dataset, Sampler
from PIL import Image
import random


VALID_IMAGE_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
)


class UnifiedForgeryDataset(Dataset):
    def __init__(self, dataset_root, transform=None, class_to_label=None):
        self.dataset_root = os.path.abspath(dataset_root)
        self.transform = transform
        self.class_to_label = class_to_label or {
            "0_real": 0,
            "1_gan": 1,
            "2_diff": 2,
        }

        self.samples = []
        for class_name, label in self.class_to_label.items():
            class_dir = os.path.join(self.dataset_root, class_name)
            if not os.path.isdir(class_dir):
                raise FileNotFoundError(f"Missing class folder: {class_dir}")

            for root, _, files in os.walk(class_dir):
                for file_name in files:
                    if file_name.lower().endswith(VALID_IMAGE_EXTENSIONS):
                        self.samples.append((os.path.join(root, file_name), label))

        if len(self.samples) == 0:
            raise RuntimeError(f"No images found in {self.dataset_root}")

        self.targets = [label for _, label in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


class BalancedBatchSampler(Sampler):
    """Builds per-batch class composition as 50% real, 25% GAN, 25% diffusion."""

    def __init__(self, labels, batch_size, drop_last=True):
        self.labels = list(labels)
        self.batch_size = batch_size
        self.drop_last = drop_last

        if self.batch_size % 4 != 0:
            raise ValueError("batch_size must be divisible by 4 for 50/25/25 sampling")

        self.class_to_indices = {0: [], 1: [], 2: []}
        for idx, label in enumerate(self.labels):
            if label in self.class_to_indices:
                self.class_to_indices[label].append(idx)

        if any(len(self.class_to_indices[label]) == 0 for label in [0, 1, 2]):
            raise ValueError("BalancedBatchSampler requires labels 0, 1, and 2")

        self.num_real = self.batch_size // 2
        self.num_gan = self.batch_size // 4
        self.num_diff = self.batch_size // 4

    def __len__(self):
        if self.drop_last:
            return min(
                len(self.class_to_indices[0]) // self.num_real,
                len(self.class_to_indices[1]) // self.num_gan,
                len(self.class_to_indices[2]) // self.num_diff,
            )

        return max(
            (len(self.class_to_indices[0]) + self.num_real - 1) // self.num_real,
            (len(self.class_to_indices[1]) + self.num_gan - 1) // self.num_gan,
            (len(self.class_to_indices[2]) + self.num_diff - 1) // self.num_diff,
        )

    def __iter__(self):
        shuffled = {
            label: random.sample(indices, len(indices))
            for label, indices in self.class_to_indices.items()
        }

        num_batches = len(self)
        ptr = {0: 0, 1: 0, 2: 0}

        for _ in range(num_batches):
            batch = []
            class_requirements = {0: self.num_real, 1: self.num_gan, 2: self.num_diff}

            for label, amount in class_requirements.items():
                if ptr[label] + amount > len(shuffled[label]):
                    if self.drop_last:
                        return
                    shuffled[label] = random.sample(self.class_to_indices[label], len(self.class_to_indices[label]))
                    ptr[label] = 0

                batch.extend(shuffled[label][ptr[label]: ptr[label] + amount])
                ptr[label] += amount

            random.shuffle(batch)
            yield batch


class Dataset_Creator:
    def __init__(self, dataset_path, batch_size, num_workers=0, img_resolution=256, crop_resolution=224):
        self.dataset_path = dataset_path
        self.batch_size = batch_size
        self.num_workers = num_workers

        self.unified_class_to_label = {
            "0_real": 0,
            "1_gan": 1,
            "2_diff": 2,
        }

        self.all_dataset = {
            "val": ["airplane", "bird", "bottle", "car", "chair", "diningtable", "horse", "person", "sheep", "train", "bicycle", "boat", "bus", "cat", "cow", "dog", "motorbike", "pottedplant", "sofa", "tvmonitor"],
            "test": ["biggan", "crn", "cyclegan", "deepfake", "gaugan", "imle", "progan", "san", "seeingdark", "stargan", "stylegan", "stylegan2", "whichfaceisreal", "DDPM", "DMBGIS", "IDDPM", "LDM", "PDS", "PNDM", "STSP4"] + ['dalle', 'glide_50_27', 'glide_100_10', 'glide_100_27', 'guided', 'ldm_100', 'ldm_200', 'ldm_200_cfg']
        }

        self.transforms = {
            "train": transforms.Compose([
                transforms.Resize((img_resolution, img_resolution)),
                transforms.RandomCrop(crop_resolution),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]),
            "val": transforms.Compose([
                transforms.Resize((img_resolution, img_resolution)),
                transforms.CenterCrop(crop_resolution),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]),
            "test": transforms.Compose([
                transforms.Resize((img_resolution, img_resolution)),
                transforms.CenterCrop(crop_resolution),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        }
        
    
    def build_dataset(self, spilt_dataset, selected_subsets="all"):
        assert spilt_dataset in self.all_dataset.keys()

        if selected_subsets == "all":
            selected_subsets = self.all_dataset[spilt_dataset]
        else:
            assert isinstance(selected_subsets, list)
            for subset in selected_subsets:
                # assert subset in self.all_dataset[spilt_dataset]
                pass

        
        sub_datasets = []
        for subset in selected_subsets:
            subset_path = os.path.join(self.dataset_path, spilt_dataset, subset)
            # identify multi-classes subset
            
            if "0_real" in os.listdir(subset_path) and (
                "1_fake" in os.listdir(subset_path)
                or "1_gan" in os.listdir(subset_path)
                or "2_diff" in os.listdir(subset_path)
            ):
                sub_datasets.append(ImageFolder(
                    subset_path,
                    self.transforms[spilt_dataset]
                ))
            elif spilt_dataset == "test":
                tmp_datasets = []
                for sub_class in os.listdir(subset_path):
                    tmp_datasets.append(ImageFolder(
                        os.path.join(subset_path, sub_class),
                        self.transforms[spilt_dataset]
                    ))
                sub_datasets.append(ConcatDataset(tmp_datasets))
            else:
                for sub_class in os.listdir(subset_path):
                    sub_datasets.append(ImageFolder(
                        os.path.join(subset_path, sub_class),
                        self.transforms[spilt_dataset]
                    ))
        
        if spilt_dataset == "test":
            return sub_datasets, selected_subsets

        return ConcatDataset(sub_datasets)

    def build_unified_train_dataset(self):
        dataset_root = os.path.abspath(self.dataset_path)
        if not os.path.isdir(dataset_root):
            raise FileNotFoundError(f"dataset_path does not exist: {dataset_root}")

        if not os.path.isdir(os.path.join(dataset_root, "0_real")):
            candidate_root = os.path.join(dataset_root, "dataset")
            if os.path.isdir(os.path.join(candidate_root, "0_real")):
                dataset_root = candidate_root

        train_dataset = UnifiedForgeryDataset(
            dataset_root=dataset_root,
            transform=self.transforms["train"],
            class_to_label=self.unified_class_to_label,
        )
        balanced_sampler = BalancedBatchSampler(
            labels=train_dataset.targets,
            batch_size=self.batch_size,
            drop_last=True,
        )
        return train_dataset, balanced_sampler
