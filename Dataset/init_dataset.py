from Dataset.cifar import CIFAR10
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import datasets
from torchvision.datasets import STL10
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

'''
Initialize Dataset
'''

class Cifar10FL(Dataset):
    def __init__(self,root,dataidxs=None,train=True,transform=None, target_transform=None, download=True, noise_type=None, noise_rate=0.1):
        self.root = root
        # Ensure dataidxs is integer array
        if dataidxs is not None:
            self.dataidxs = np.array(dataidxs, dtype=np.int64)
        else:
            self.dataidxs = None
        self.train = train
        self.transform = transform
        self.target_transform = target_transform
        self.download = download
        self.noise_type = noise_type
        self.noise_rate = noise_rate
        self.data, self.target = self.Construct_Participant_Dataset()
        self.classes = 10
        
    def Construct_Participant_Dataset(self):
        cifar_dataobj = CIFAR10(self.root, self.train, self.transform, self.target_transform, self.download, self.noise_type, self.noise_rate)
        if torchvision.__version__ == '0.2.1':
            if self.train:
                data, target = cifar_dataobj.train_data, np.array(cifar_dataobj.train_noisy_labels)
            else:
                data, target = cifar_dataobj.test_data, np.array(cifar_dataobj.test_labels)
        else:
            if self.train:
                data = cifar_dataobj.train_data
                target = np.array(cifar_dataobj.train_labels)
            else:
                data = cifar_dataobj.test_data
                target = np.array(cifar_dataobj.test_labels)
        if self.dataidxs is not None:
            data = data[self.dataidxs]
            target = target[self.dataidxs]
        return data, target
    def __getitem__(self, index):
        img, target = self.data[index], self.target[index]
        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)
        
        return img, target
    def __len__(self):
        return len(self.data)

class STL10FL(Dataset):
    def __init__(self, root, dataidxs=None, train=True, transform=None, target_transform=None, download=True, noise_type=None, noise_rate=0):
        self.root = root
        # Ensure dataidxs is integer array
        if dataidxs is not None:
            self.dataidxs = np.array(dataidxs, dtype=np.int64)
        else:
            self.dataidxs = None
        self.train = train
        self.transform = transform
        self.target_transform = target_transform
        self.download = download
        self.noise_type = noise_type
        self.noise_rate = noise_rate
        self.data, self.target = self.Construct_Participant_Dataset()
        self.classes = 10

    def Construct_Participant_Dataset(self):
        # STL-10 uses 'train', 'test', and 'unlabeled' splits
        # Use 'unlabeled' (100k images) for public dataset, 'test' for evaluation
        split = 'unlabeled' if self.train else 'test'
        stl_dataobj = STL10(self.root, split=split, transform=None, target_transform=None, download=self.download)

        # STL10 data is in format (N, 3, 96, 96), we need (N, 96, 96, 3)
        data = np.transpose(stl_dataobj.data, (0, 2, 3, 1))
        target = np.array(stl_dataobj.labels)

        # Apply noise if specified (similar to CIFAR)
        if self.train and self.noise_type is not None and self.noise_rate > 0:
            target = self._add_noise(target)

        if self.dataidxs is not None:
            # Use modulo to handle indices, allowing reuse of data if needed
            valid_idxs = self.dataidxs % len(data)
            data = data[valid_idxs]
            target = target[valid_idxs]
        return data, target

    def _add_noise(self, labels):
        """Add label noise similar to CIFAR implementation"""
        n_samples = len(labels)
        n_noisy = int(self.noise_rate * n_samples)
        noisy_idx = np.random.choice(n_samples, n_noisy, replace=False)

        if self.noise_type == 'symmetric':
            # Random label flipping
            for idx in noisy_idx:
                labels[idx] = np.random.randint(0, 10)
        elif self.noise_type == 'pairflip':
            # Flip to next class
            for idx in noisy_idx:
                labels[idx] = (labels[idx] + 1) % 10

        return labels

    def __getitem__(self, index):
        img, target = self.data[index], self.target[index]

        # Convert numpy array to PIL Image for transforms
        img = Image.fromarray(img.astype('uint8'))

        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.data)


def load_init_dataset(dataset_name, datadir, train=True, transform=None, dataidxs=None):
    """Load dataset by name for Dirichlet partitioning.

    Uses the same dataset classes as get_dataloader() to ensure index consistency.

    Args:
        dataset_name: Name of the dataset (e.g., 'cifar10', 'stl10')
        datadir: Directory containing the dataset
        train: If True, load training set; if False, load test set
        transform: Optional transform to apply
        dataidxs: Optional indices to select subset

    Returns:
        Dataset object with .targets or .target attribute containing labels
    """
    dataset_name_lower = dataset_name.lower().replace('-', '').replace('_', '')

    if dataset_name_lower in ['cifar10']:
        dataset = Cifar10FL(root=datadir, dataidxs=dataidxs, train=train, transform=transform)
        # Add targets attribute for compatibility
        dataset.targets = dataset.target

    elif dataset_name_lower in ['stl10']:
        dataset = STL10FL(root=datadir, dataidxs=dataidxs, train=train, transform=transform)
        dataset.targets = dataset.target

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. "
                        f"Supported datasets: cifar10, stl10")

    return dataset


if __name__=='__main__':
    dataset_name = 'cifar_10'
    dataset_root = r'./Dataset/'+dataset_name
    noise_type = None #[pairflip, symmetric]
    noise_rate = 0

    Cifar10FLParticipants = Cifar10FL(root=dataset_root,noise_type=noise_type, noise_rate=noise_rate, download=True)
    Cifar10FLTest  = Cifar10FL(root=dataset_root,train=False)