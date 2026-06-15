from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import random
import numpy as np
from io import BytesIO
import subprocess
import shutil
import sys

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


class ImageUpscaling:
    """Upscale images using Real-ESRGAN inference script."""
    
    def __init__(self, outscale: float = 3.5):
        """
        Initialize Real-ESRGAN upscaler.
        
        Args:
            outscale: Output scale factor (can be arbitrary, e.g., 3.5)
        """
        self.outscale = outscale
        self.inference_script = Path("models/Real-ESRGAN/inference_realesrgan.py")
        self.input_dir = Path("temp_realesrgan_input")
        self.output_dir = Path("temp_realesrgan_output")
        
        # Clean and create temporary directories
        if self.input_dir.exists():
            shutil.rmtree(self.input_dir)
        if self.output_dir.exists():
            shutil.rmtree(self.output_dir)
        self.input_dir.mkdir(exist_ok=True)
        self.output_dir.mkdir(exist_ok=True)
        
        if not self.inference_script.exists():
            raise FileNotFoundError(f"Real-ESRGAN inference script not found at {self.inference_script}")
        
        print(f"Real-ESRGAN upscaler initialized (outscale: {outscale}x)")
    
    def upscale(self, image: Image.Image) -> Image.Image:
        """
        Upscale image using Real-ESRGAN inference script.
        
        Args:
            image: PIL Image to upscale
            
        Returns:
            Upscaled PIL Image
        """
        # Save input image temporarily
        input_path = self.input_dir / "input.png"
        image.save(input_path)
        
        # Get the Python executable from the current environment
        
        python_exe = sys.executable
        
        # Run Real-ESRGAN inference
        cmd = [
            python_exe,
            str(self.inference_script),
            "-n", "RealESRGAN_x4plus",
            "-i", str(self.input_dir),
            "-o", str(self.output_dir),
            "--outscale", str(self.outscale)
        ]
        
        print(f"  Running Real-ESRGAN inference...")
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Real-ESRGAN inference failed with exit code {e.returncode}")
            raise
        
        # Load upscaled image
        output_path = self.output_dir / "input_out.png"
        if output_path.exists():
            upscaled = Image.open(output_path).convert("RGB")
            return upscaled
        else:
            raise FileNotFoundError(f"Upscaled image not found at {output_path}")
    
    def cleanup(self):
        """Clean up temporary directories."""
        if self.input_dir.exists():
            shutil.rmtree(self.input_dir)
        if self.output_dir.exists():
            shutil.rmtree(self.output_dir)


if __name__ == "__main__":
    dataset_dir = Path("data/VisDrone2019-DET-test-dev/images")
    dataset = VisDroneDataset(dataset_dir)
    print(f"Loaded {len(dataset)} images from {dataset_dir}")
    if len(dataset) == 0:
        raise ValueError(f"No images found in {dataset_dir}")
    
    plots_dir = Path("plots")
    plots_dir.mkdir(exist_ok=True)
    
    degrader = ImageDegradation()
    upscaler = ImageUpscaling(outscale=4)
    
    try:
        # Select 5 random images for comparison
        psnr_results = []
        num_images = min(5, len(dataset))
        random_indices = random.sample(range(len(dataset)), num_images)
        
        # Create three separate figures
        fig_orig, axes_orig = plt.subplots(1, num_images, figsize=(16, 4), squeeze=False)
        fig_degr, axes_degr = plt.subplots(1, num_images, figsize=(16, 4), squeeze=False)
        fig_rest, axes_rest = plt.subplots(1, num_images, figsize=(16, 4), squeeze=False)
        axes_orig = axes_orig[0]
        axes_degr = axes_degr[0]
        axes_rest = axes_rest[0]
        fig_degr.suptitle("Degraded (0.25x, Q=20)")
        fig_rest.suptitle("Restored")
        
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
            
            # Upscale degraded using Real-ESRGAN
            print(f"Upscaling image {idx}...")
            restored = upscaler.upscale(degraded)
            
            # Display original
            axes_orig[i].imshow(original)
            axes_orig[i].set_title(f"Original [{idx}]")
            axes_orig[i].axis("off")
            
            # Display degraded (temporarily upscaled with nearest neighbor)
            axes_degr[i].imshow(degraded_upscaled)
            axes_degr[i].axis("off")
            
            # Display Real-ESRGAN restored
            axes_rest[i].imshow(restored)
            axes_rest[i].axis("off")
            # Calculate PSNR for evaluation
            def calculate_psnr(img1, img2):
                # Resize restored to match original for comparison if necessary
                if img1.size != img2.size:
                    img2 = img2.resize(img1.size, Image.Resampling.BICUBIC)
                
                i1 = np.array(img1).astype(np.float64)
                i2 = np.array(img2).astype(np.float64)
                mse = np.mean((i1 - i2) ** 2)
                if mse == 0:
                    return float('inf')
                return 20 * np.log10(255.0 / np.sqrt(mse))

            psnr_val = calculate_psnr(original, restored)
            axes_rest[i].set_xlabel(f"PSNR: {psnr_val:.2f} dB")
            psnr_results.append(f"Image {idx}: {psnr_val:.2f} dB")
            print(f"  PSNR for image {idx}: {psnr_val:.2f} dB")
        
        fig_orig.tight_layout()
        fig_degr.tight_layout()
        fig_rest.tight_layout()
        fig_orig.savefig(plots_dir / "original_images.png", dpi=100, bbox_inches="tight")
        fig_degr.savefig(plots_dir / "degraded_images.png", dpi=100, bbox_inches="tight")
        fig_rest.savefig(plots_dir / "restored_images.png", dpi=100, bbox_inches="tight")

        # Log PSNR results to a file
        log_path = plots_dir / "psnr_results.txt"
        log_path.write_text("\n".join(psnr_results))
        print(f"PSNR results logged to {log_path}")
        plt.show()
    
    finally:
        # Clean up temporary directories
        upscaler.cleanup()
        print("Cleanup completed")
