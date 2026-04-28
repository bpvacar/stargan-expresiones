"""Image transforms for CelebA training, testing, and inference."""
from torchvision import transforms
import config


def get_train_transform():
    return transforms.Compose([
        transforms.CenterCrop(config.CROP_SIZE),
        transforms.Resize(config.IMAGE_SIZE),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def get_test_transform():
    return transforms.Compose([
        transforms.CenterCrop(config.CROP_SIZE),
        transforms.Resize(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def get_inference_transform():
    """For webcam/arbitrary images (no center crop, already face-cropped)."""
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
