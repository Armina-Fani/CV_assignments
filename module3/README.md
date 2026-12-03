# Module 3: Image Blurring — Spatial vs. Frequency-Domain Filtering


This module blurs an image in two ways and shows that both give the same result:

1. Spatial domain: convolving the image directly with a smoothing kernel (box or Gaussian).
2. Frequency domain: multiplying the Fourier transform of the image by the Fourier transform of the kernel, then taking the inverse transform.

By the convolution theorem these are mathematically the same operation. The image and kernel are zero-padded before the FFT so the result is a true linear convolution, not a circular one.

## Files

| File / folder | Description |
| --- | --- |
| `smoothing.py` | The script: spatial blur, FFT blur, and the comparison |
| `grayCat.avif`, `colorfulCat.avif` | Test images |
| `box_output/` | Results with the box filter |
| `gaussian_output/` | Results with the Gaussian filter |
| `boxSmoothingExample.jpeg`, `gaussianSmoothingExample.jpeg` | Example comparisons shown on the website |

## How to run

```bash
python smoothing.py --image path/to/image.jpg --filter both --kernel_sizes 1,15,33,55,101,173
```

- `--filter`: `box`, `gaussian` or `both` (default `both`)
- `--kernel_sizes`: comma-separated **odd** kernel sizes (even sizes are skipped)
- `--out_dir`: output folder (default `module3_output`)

## Output

For each kernel size, a comparison image with five panels, left to right:

original | spatial blur | spectrum before smoothing | spectrum after smoothing | frequency-domain blur

and `equivalence_summary.csv` with the mean and maximum absolute difference between the two methods.
