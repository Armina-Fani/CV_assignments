# Module 2: Camera Calibration and Object Size Estimation


This module calibrates a smartphone camera and then uses the perspective projection (pinhole camera) equations to measure the real-world size of objects from a single photo taken at a known distance.

## Files

| File / folder | Description |
| --- | --- |
| `calibrateCamera.py` | Step 1: calibrates the camera from chessboard photos (OpenCV) |
| `calibrationImages/` | The chessboard photos used for calibration |
| `camera_calibration.npz` | Calibration result: intrinsic matrix K and distortion coefficients |
| `calibration_report.txt` | Readable summary of the calibration |
| `objects/measureObject.py` | Step 2: measures an object's size by clicking two points on a photo |
| `objects/` | Photos of the 20 objects used for validation |
| `objects/ground_truth.csv` | Distance and true (tape-measured) length of each object |
| `objects/validation_results.csv` | Estimated lengths, errors and summary statistics |

## How to run

**1. Calibrate the camera** (9 × 6 chessboard, 24 mm squares):

```bash
python calibrateCamera.py --images ./calibrationImages --cols 9 --rows 6 --square_size 24
```

**2. Measure one object** (click its two endpoints, then press `q`):

```bash
python objects/measureObject.py --image path/to/photo.jpg --calib camera_calibration.npz --distance_mm 2103
```

**3. Validation on all 20 objects:**

```bash
python objects/measureObject.py --batch objects/ground_truth.csv --calib camera_calibration.npz
```
