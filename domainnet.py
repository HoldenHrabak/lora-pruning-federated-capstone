"""
domainnet.py: the DomainNet image dataset, cut down the way FedRA and LoRA-FAIR use it.

DomainNet has the same 345 object classes drawn in six styles ("domains"):
clipart, infograph, painting, quickdraw, real (photos) and sketch.
Both papers keep only the FIRST 100 classes (labels 0-99).

Expected folder (what get_domainnet.sh leaves in /scratch/hhh58/domainnet):
    clipart/aircraft_carrier/clipart_001_000005.jpg ...   the images
    clipart_train.txt, clipart_test.txt, ...                the official split lists
Each line of a split list is:   clipart/aircraft_carrier/clipart_001_000005.jpg 0
                                (path of one image)                          (its label)
"""
import os

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

DOMAINS = ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"]


class DomainNet(Dataset):
    """One domain, one split ("train" or "test"), first `classes` classes only."""

    def __init__(self, root, domain, split, transform, classes=100):
        self.root, self.transform = root, transform
        self.items = []                                    # (image path, label) pairs
        with open(os.path.join(root, f"{domain}_{split}.txt")) as f:
            for line in f:
                path, label = line.strip().rsplit(" ", 1)
                if int(label) < classes:                   # keep labels 0-99, drop the other 245 classes
                    self.items.append((path, int(label)))
        if not self.items:
            raise RuntimeError(f"No images listed for {domain} {split} in {root}")
        first = os.path.join(root, self.items[0][0])
        if not os.path.exists(first):                      # fail right away if the unzip did not finish
            raise FileNotFoundError(f"{first} is missing. Did the unzip job finish?")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        image = Image.open(os.path.join(self.root, path)).convert("RGB")   # a few files are gray or CMYK
        return self.transform(image), label


def domainnet_transforms(size, mean, std):
    """DomainNet images come in many shapes, so every image is squashed to size x size.
    Training images are also flipped left-right half of the time (same as the CIFAR runs)."""
    norm = transforms.Normalize(mean, std)
    train_tf = transforms.Compose([transforms.Resize((size, size)), transforms.RandomHorizontalFlip(),
                                   transforms.ToTensor(), norm])
    test_tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), norm])
    return train_tf, test_tf
