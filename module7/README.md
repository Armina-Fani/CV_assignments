# Module 7

Computer Vision. Each script has a README block at the top with details.

| File | What it does |
|---|---|
| `stereo_core.py` | Shared code: pose from the essential matrix (+ refinement), rectification, NCC matching, triangulation, rectangle/circle/polygon sizes, figures |
| `stereo_calibrate.py` | Stereo calibration (R, T in mm) from chessboard pairs, with the Module 2 intrinsics fixed |
| `stereo_measure.py` | Object size from a stereo pair: Z = f B / d first, then X, Y and 3-D lengths; batch validation |
| `derivation/part2Derivation.pdf` | the handwritten uncalibrated-stereo derivation |
| `calibrate_video.py` | Calibrates the phone's video mode from a chessboard video |
| `room_dimensions.py` | Wall width and room height from a sliding-phone video; room L × W × H |
| `module7.js` | Browser version for the Module 7 tab of `index.html` |


Run everything from inside `module7/`. The Module 2 calibration is read from `../module2/camera_calibration.npz`.

I have included the original image pairs I used for part A in low resolution, but the videos were too large to upload so they are not available on this github.
