from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
import matplotlib.pyplot as plt
import random

class VisDroneDataset(Dataset):
    def __init__(self, root: Path, transform=None) -> None:
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Source directory not found: {root}")

        self.root = root
        self.transform = transform
        self.image_extensions = {".jpg", ".jpeg", ".png"}
        self.image_paths = sorted(
            p for p in root.iterdir() if p.is_file() and p.suffix.lower() in self.image_extensions
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        return image


if __name__ == "__main__":
    dataset_dir = Path("data/VisDrone2019-DET-test-dev/images")
    dataset = VisDroneDataset(dataset_dir)
    print(f"Loaded {len(dataset)} images from {dataset_dir}")
    
    # Create plots folder if it doesn't exist
    plots_dir = Path("plots")
    plots_dir.mkdir(exist_ok=True)
    
    # Select 10 random images
    num_images = min(10, len(dataset))
    random_indices = random.sample(range(len(dataset)), num_images)
    
    fig, axes = plt.subplots(2, 5, figsize=(16, 7))
    axes = axes.flatten()
    
    for i, idx in enumerate(random_indices):
        image = dataset[idx]
        axes[i].imshow(image)
        axes[i].set_title(f"Image {idx}")
        axes[i].axis("off")
    
    # Hide unused subplots
    for i in range(len(random_indices), len(axes)):
        axes[i].axis("off")
    
    plt.tight_layout()
    output_path = plots_dir / "visualization.png"
    plt.savefig(output_path, dpi=100, bbox_inches="tight")
    print(f"Visualization saved to {output_path}")
    plt.show()
