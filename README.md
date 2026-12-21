# CCTV Image Enhancement

This project tests how well the **Real-ESRGAN** super-resolution model can restore images that were artificially degraded to resemble footage from CCTV cameras.

## Why does this matter?

- Better image quality makes it possible to **identify objects** such as car license plates or people.
- The techniques used to improve image quality also apply in other fields, so progress in this domain (enhancement of CCTV images) leads to progress elsewhere, for example in diagnosing diseases using medical images.

### What causes low-quality CCTV images?

- lighting problems,
- large distance from the observed object,
- low camera resolution,
- excessive image compression,
- environmental conditions (e.g. rain, fog, dust on the lens).

## Dataset

[VisDrone-Dataset](https://github.com/VisDrone/VisDrone-Dataset) consists of videos and just over 10,000 images captured by drones. The experiment uses images from the `VisDrone2019-DET-test-dev` split that contains 1610 images.

### Sample visualization

Randomly selected original images from the dataset:

![Original images](plots/original_images.png)

## Preprocessing (image degradation)

To simulate a low-quality CCTV image, each picture is degraded in three steps (the `ImageDegradation` class in `src/main.py`):

| Step | Parameter | Value |
|------|-----------|-------|
| Resolution reduction (bicubic interpolation) | `scale` | 0.25 (25% of the original size) |
| JPEG compression | `quality` | 20 (on a 1–95 scale, lower means stronger compression) |
| Gaussian noise | `noise_level` | 0.05 (standard deviation relative to the pixel value range) |

### Visualization

The same images after degradation (scaled back to the original size with nearest-neighbor interpolation for display only):

![Degraded images](plots/degraded_images.png)

## Model: Real-ESRGAN

The project uses [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) with the `RealESRGAN_x4plus` weights and an upscaling factor of `outscale=4`. This brings an image reduced to 25% back to its original size.

**Why Real-ESRGAN?** It addresses the practical image quality problems found in CCTV footage. The model was trained on data with realistic, complex degradations (blur, noise, JPEG compression), not just simple downscaling.

## Results

Images restored by Real-ESRGAN, with PSNR computed against the original:

![Restored images](plots/restored_images.png)

| Image (dataset index - it is visible next to each image located in the first plot occuring in this document) | PSNR [dB] |
|-----------------------|-----------|
| 435  | 21.76 |
| 316  | 22.60 |
| 638  | 20.73 |
| 52   | 22.44 |
| 1464 | 23.36 |
| **Mean** | **22.18** |

Results are saved to `plots/psnr_results.txt`. Images are sampled randomly on each run, so the specific images and values may differ.

## Conclusions

- Real-ESRGAN clearly removes noise and JPEG compression artifacts, but the restored images have less details than in their original versions.
- PSNR values of about 21–23 dB show, however, that recovering detail after such strong degradation (4× lower resolution, heavy compression and noise) is limited.

## Future work

- Test other degradation parameters and other degradation techniques (e.g. motion blur, low light, weather conditions).
- Try other datasets.
- Fine-tune on a chosen dataset and measure its effect on restoration quality.

## Project structure

```
/cctv-image-enhancement
├── src/
│   └── main.py            # data loading, degradation, Real-ESRGAN upscaling, PSNR, plots
├── data/                  # VisDrone dataset (not in the repository)
│   └── VisDrone2019-DET-test-dev/images/
├── models/
│   └── Real-ESRGAN/       # cloned Real-ESRGAN repository + weights (not in the repository)
│       └── weights/RealESRGAN_x4plus.pth
├── plots/                 # generated visualizations and PSNR results
└── requirements.txt
```

## Getting started

1. Create a virtual environment with **Python 3.11 or older** (`torch==2.0.1` from `requirements.txt` has no builds for newer Python versions) and install the dependencies (PyTorch 2.0.1 with CUDA 11.8):

   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   source .venv/bin/activate     # Linux / macOS
   pip install -r requirements.txt
   pip install pillow matplotlib
   ```

2. Download the VisDrone dataset (the `VisDrone2019-DET-test-dev` split) and extract it so the images are in `data/VisDrone2019-DET-test-dev/images/`.

3. Clone Real-ESRGAN into `models/Real-ESRGAN` and download the `RealESRGAN_x4plus.pth` weights into `models/Real-ESRGAN/weights/`:

   ```bash
   git clone https://github.com/xinntao/Real-ESRGAN.git models/Real-ESRGAN
   ```

   Then install Real-ESRGAN in development mode (required on every operating system). This step generates `realesrgan/version.py`, which is not part of the Git repository; without it `src/main.py` fails with `ModuleNotFoundError: No module named 'realesrgan.version'`:

   ```bash
   cd models/Real-ESRGAN
   python setup.py develop
   cd ../..
   ```

4. Run the script **from the project root** (it uses relative paths):

   ```bash
   python src/main.py
   ```

   The script samples 5 images, degrades them, restores them with Real-ESRGAN, and saves the plots and PSNR results in `plots/`.
