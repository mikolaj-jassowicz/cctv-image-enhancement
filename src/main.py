from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import random
import numpy as np
from io import BytesIO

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


class ImageDegradation:
    """Apply image degradation techniques to simulate low-quality CCTV camera footage."""
    
    @staticmethod
    def degrade(image: Image.Image, scale: float = 0.5, quality: int = 30, 
                add_noise: bool = False, noise_level: float = 0.01) -> Image.Image:
        """
        Degrade image by reducing resolution and applying compression.
        
        Args:
            image: PIL Image to degrade
            scale: Scale factor for resolution reduction (0.5 = 50% of original)
            quality: JPEG quality (1-95, lower = more compression artifacts)
            add_noise: Whether to add Gaussian noise
            noise_level: Standard deviation of noise as fraction of pixel range
            
        Returns:
            Degraded PIL Image
        """
        # Step 1: Reduce resolution
        new_width = int(image.width * scale)
        new_height = int(image.height * scale)
        degraded = image.resize((new_width, new_height), Image.Resampling.BICUBIC)
        
        # Step 2: Apply JPEG compression
        buffer = BytesIO()
        degraded.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        degraded = Image.open(buffer).convert("RGB")
        
        # Step 3: Add noise if requested
        if add_noise:
            degraded_array = np.array(degraded, dtype=np.float32) / 255.0
            noise = np.random.normal(0, noise_level, degraded_array.shape)
            degraded_array = np.clip(degraded_array + noise, 0, 1)
            degraded = Image.fromarray((degraded_array * 255).astype(np.uint8))
        
        return degraded


if __name__ == "__main__":
    dataset_dir = Path("data/VisDrone2019-DET-test-dev/images")
    dataset = VisDroneDataset(dataset_dir)
    print(f"Loaded {len(dataset)} images from {dataset_dir}")
    
    plots_dir = Path("plots")
    plots_dir.mkdir(exist_ok=True)
    
    degrader = ImageDegradation()
    
    # Select 5 random images for comparison
    num_images = min(5, len(dataset))
    random_indices = random.sample(range(len(dataset)), num_images)
    
    # Create figure with 2 rows (original and degraded) and num_images columns
    fig, axes = plt.subplots(2, num_images, figsize=(16, 7))
    if num_images == 1:
        axes = axes.reshape(2, 1)
    
    for i, idx in enumerate(random_indices):
        original = dataset[idx]
        
        # Degrade the image (25% resolution, very low JPEG quality, strong noise)
        degraded = degrader.degrade(
            original, 
            scale=0.25, 
            quality=20, 
            add_noise=True, 
            noise_level=0.05
        )
        
        # Temporarily upscale degraded for visualization (display purposes only)
        degraded_upscaled = degraded.resize(
            (original.width, original.height), 
            Image.Resampling.NEAREST
        )
        
        # Display original
        axes[0, i].imshow(original)
        axes[0, i].set_title(f"Original [{idx}]")
        axes[0, i].axis("off")
        
        # Display degraded (upscaled for comparison)
        axes[1, i].imshow(degraded_upscaled)
        axes[1, i].set_title(f"Degraded (0.25x, Q=20)")
        axes[1, i].axis("off")
    
    plt.tight_layout()
    output_path = plots_dir / "degradation_comparison.png"
    plt.savefig(output_path, dpi=100, bbox_inches="tight")
    print(f"Degradation comparison saved to {output_path}")
    plt.show()
