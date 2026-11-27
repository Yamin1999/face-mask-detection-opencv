# Face Mask Detection

Detects faces in a webcam stream, a video file or a still image, and labels each face **Mask** (green box) or **No Mask** (red box) with a confidence score. It uses OpenCV for face detection and a MobileNetV2 classifier built with TensorFlow/Keras, and runs in real time on a CPU.

## Demo

Screenshots from the live webcam view:

| Without a mask | With a mask |
|:---:|:---:|
| ![Webcam frame labelled "No Mask" with a red box](assets/no_mask.png) | ![Webcam frame labelled "Mask" with a green box](assets/mask.png) |

The label switches as soon as the mask comes off or goes back on:

![Webcam recording: the mask is taken off, then put back on, and the label changes between Mask and No Mask](assets/webcam_demo.gif)

The GIF is a 13-second extract from the [full 35-second recording](assets/webcam_demo.mp4). Both were recorded with `python detect_mask_video.py --output webcam.mp4` on a laptop webcam, with no GPU.

## How it works

Every frame or image goes through two models:

```
image / video frame
        │
        ▼
1. Face detector ── OpenCV DNN, ResNet-10 SSD (face_detector/)
        │           keeps detections with confidence > 0.5
        ▼
   face crops, resized to 224×224
        │
        ▼
2. Mask classifier ── MobileNetV2 + small dense head (mask_detector.h5)
        │             outputs P(mask) and P(no mask)
        ▼
   box + label drawn on the frame, e.g. "Mask: 99.21%"
```

The face detector is a pre-trained model and is used as-is. Only the mask classifier is trained in this project (see [Training your own model](#training-your-own-model)).

## Project structure

```
.
├── detect_mask_video.py    # webcam / video file detection (+ recording, snapshots)
├── detect_mask_image.py    # still-image detection
├── train_mask_detector.py  # trains the mask classifier
├── mask_detector.h5        # trained mask classifier (Keras HDF5)
├── face_detector/
│   ├── deploy.prototxt                           # face detector architecture
│   └── res10_300x300_ssd_iter_140000.caffemodel  # face detector weights
├── dataset/
│   ├── with_mask/          # 1,915 images
│   └── without_mask/       # 1,918 images
├── assets/                 # demo screenshots, GIF and video used in this README
├── plot.png                # training curves for the included model
└── requirements.txt
```

## Setup

You need **Python 3.10–3.13**; 3.12 is recommended. TensorFlow has no stable release for Python 3.14 yet, so a newer system Python won't work.

With [uv](https://docs.astral.sh/uv/), which can download Python 3.12 for you:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

Or with plain `pip`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested on Linux with Python 3.12, TensorFlow 2.21 (Keras 3.15), OpenCV 4.14 and NumPy 2.5, on CPU only. No GPU is needed.

> **Keep OpenCV on 4.x.** OpenCV 5 removed support for Caffe models, which the face detector uses. `requirements.txt` pins `opencv-python<5` for this reason.

## Usage

All commands are run from the project folder with the virtual environment active.

### Live webcam

```bash
python detect_mask_video.py
```

A window opens with the annotated camera feed. In that window:

| Key | Action |
|-----|--------|
| `q` | quit |
| `s` | save the current annotated frame as `snapshot_<date>-<time>_<n>.jpg` |

If you have more than one camera, choose one with `--camera 1`.

### Record the webcam to a file

```bash
python detect_mask_video.py --output webcam_result.mp4
```

The preview window still opens. The recording stops and is saved when you press `q`. Webcam recordings are saved at 15 fps and play back in real time, whatever speed the detector runs at.

OpenCV saves `.mp4` files with the older MPEG-4 (`mp4v`) codec. Desktop players such as VLC play it, but most web browsers don't. Before sharing a recording on the web, convert it to H.264 with [ffmpeg](https://ffmpeg.org/):

```bash
ffmpeg -i webcam_result.mp4 -c:v libx264 -pix_fmt yuv420p -movflags +faststart webcam_result_h264.mp4
```

### Video file

```bash
python detect_mask_video.py --video input.mp4 --output result.mp4
```

Every frame is processed, so a long video takes a while. Add `--no-display` to skip the preview window, for example on a server or over SSH:

```bash
python detect_mask_video.py --video input.mp4 --output result.mp4 --no-display
```

### Still image

```bash
python detect_mask_image.py --image photo.jpg --output result.jpg
```

The script prints each face it finds, saves the annotated image if you pass `--output`, and shows it in a window until you press a key. Add `--no-display` to skip the window:

```
[INFO] found 2 face(s)
  Mask      99.96%  box=(6, 10, 299, 309)
  No Mask   99.94%  box=(309, 9, 590, 293)
[INFO] saved annotated image to result.jpg
```

### Options

| Option | Script | Default | Meaning |
|--------|--------|---------|---------|
| `-v`, `--video PATH` | video | webcam | read from a video file instead of the webcam |
| `-c`, `--camera N` | video | `0` | webcam index |
| `-i`, `--image PATH` | image | required | input image |
| `-o`, `--output PATH` | both | none | save the annotated result (`.mp4` for video, `.jpg`/`.png` for images) |
| `--no-display` | both | off | don't open a window (the video script then requires `--output`) |
| `--confidence X` | both | `0.5` | minimum face-detector confidence; lower it to catch more faces, raise it to cut false detections |
| `--width N` | video | `400` | frames are resized to this width before processing; smaller is faster |
| `-m`, `--model PATH` | both | `mask_detector.h5` | mask classifier to use |
| `-f`, `--face DIR` | both | `face_detector/` | folder with the face detector files |

**Speed:** at the default 400 px width, a 16-core CPU without a GPU processes about 12–13 frames per second.

## Training your own model

The included `mask_detector.h5` is ready to use, so you only need this step to retrain on new data or change the model.

1. Put images in two folders. The folder names are the class labels:

   ```
   dataset/
   ├── with_mask/
   └── without_mask/
   ```

2. Run:

   ```bash
   python train_mask_detector.py
   ```

   By default this **overwrites** `mask_detector.h5` and `plot.png`. To keep the included model, save the new one elsewhere:

   ```bash
   python train_mask_detector.py --model my_model.h5 --plot my_plot.png
   python detect_mask_video.py --model my_model.h5
   ```

| Option | Default | Meaning |
|--------|---------|---------|
| `-d`, `--dataset DIR` | `dataset/` | folder containing `with_mask/` and `without_mask/` |
| `-m`, `--model PATH` | `mask_detector.h5` | where to save the model (`.h5` or `.keras`) |
| `-p`, `--plot PATH` | `plot.png` | where to save the training curves |
| `-e`, `--epochs N` | `20` | number of epochs |

**What the script does:**

- Loads every image at 224×224 and splits the data 80/20 (stratified) into training and validation sets.
- Augments the training images with random rotation, zoom, shift, shear and horizontal flips.
- Starts from MobileNetV2 with ImageNet weights, freezes it, and trains only a new head: average pooling → dense layer (128 units, ReLU) → dropout 0.5 → 2-way softmax.
- Uses Adam with a learning rate of 1e-4, batch size 32 and 20 epochs.
- Prints a per-class precision/recall report, then saves the model and the loss/accuracy plot.

**Requirements:**

- About 3 GB of free RAM, because the whole dataset is loaded into memory (≈2.3 GB as float32).
- On a CPU, expect roughly 20–30 minutes for 20 epochs.
- The first run downloads the MobileNetV2 ImageNet weights (about 9 MB).

## Results

![Training loss and accuracy](plot.png)

For the included model, training accuracy levels off at about **97%** and validation accuracy at about **90%**. Validation loss stays between 0.25 and 0.35 after the first few epochs.

## Limitations

- **A face the detector misses is never classified.** The SSD face detector can miss faces that are small, turned to the side, or largely covered. Lower `--confidence` if faces are being missed.
- **The same face can get two overlapping boxes.** The detector sometimes returns two detections for one face, and both are drawn.
- **There are only two classes.** A mask worn below the nose has no separate class, and the result for it is unreliable.
- **The validation score is probably optimistic.** About 650 files in `dataset/with_mask/` are named `... copy.*`, and a few dozen images are exact duplicates. Near-identical images can land in both the training and validation sets, so real-world accuracy is likely below 90%.

## Troubleshooting

| Error or symptom | Fix |
|------------------|-----|
| `Caffe importer has been removed` | OpenCV 5 is installed. Run `pip install "opencv-python<5"`. |
| `File format not supported: filepath=mask_detector.model` | Older copies of this project named the model `mask_detector.model`, which Keras 3 refuses to load. Rename the file to `mask_detector.h5`. |
| `could not open video source: 0` | The camera is in use by another app, has a different index (try `--camera 1`), or on Linux your user isn't in the `video` group. |
| No window appears (SSH, server, container) | Use `--no-display --output result.mp4`, then open the saved file. |
| `Could not find cuda drivers ... GPU will not be used` | This is normal on a machine without an NVIDIA GPU; everything runs on the CPU. |

## Credits

- Face detector: OpenCV's ResNet-10 SSD face detector (`res10_300x300_ssd_iter_140000`), from the OpenCV DNN samples.
- Mask classifier backbone: MobileNetV2 (Sandler et al., 2018), with ImageNet weights from Keras Applications.
