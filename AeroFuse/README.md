# AeroFuse

AeroFuse is a multiscale detector for small aerial objects. At strides 4, 8 and 16, residual MSDA applies eight attention heads with dilation rates 1, 2, 3 and 4 to the concatenated features before C3k2. GDD connects adjacent levels in the bottom-up path. SAFFHead uses grouped deformable sampling and learns a fusion weight per source and location. The training code includes the size-relative regression loss.

The archive contains source code and the public model definition. Benchmark accuracy for this configuration requires a new evaluation.

## Download the source

[Download AeroFuse-source.zip](https://github.com/2677023845/yolov11/raw/refs/heads/main/AeroFuse/AeroFuse-source.zip) and extract it. From the directory containing the downloaded archive, run the following in a Linux shell.

```sh
unzip AeroFuse-source.zip
cd AeroFuse
```

## Setup

The reference environment uses Linux, Python 3.10, PyTorch 2.4.1, torchvision 0.19.1 and CUDA 12.1. Install the matching PyTorch and MMCV 2.2.0 build with compiled operators first. Then run these commands from the extracted directory in a Linux shell.

```sh
python -m pip install mmengine==0.10.7 timm==1.0.29 einops==0.8.2 PyWavelets==1.8.0 dill==0.3.9
python -m pip install -e .
python train_aerofuse.py --help
```

## Dataset

BirdUAV3 is the YOLO-format dataset for this project. Download the permanent Baidu Netdisk share and use extraction code (提取码) `ga5q`.

[BirdUAV3 on Baidu Netdisk](https://pan.baidu.com/s/1CH_Iq-aNzLJ78AwSBTXRRg)

The archive is `BirdUAV3.zip`, about 1.8 GB. The SHA-256 of the zip is `79c6bf407021f295b984152d2ec0672fe9c6fb11d3727d6015316321aac05623`.

After unzip, the folder is `BirdUAV3/` with `data.yaml`, `images/{train,val,test}` and `labels/{train,val,test}`. Splits are train 15474, val 3335 and test 3219 images (YOLO txt labels, one per image). Classes are 0 drone, 1 bird, 2 airplane and 3 helicopter.

`data.yaml` uses `path: .` and the relative train/val/test image dirs, so it can be passed to `train_aerofuse.py` as `--data /path/to/BirdUAV3/data.yaml`.

The dataset README notes it is fused from UB-SOD, FBD-SV-2024, and the visible split of the Svanstrom drone-detection set (Video_V). Svanstrom frames are named `svan_*` and keep that dataset's video-level train/val/test split.

## Training

Supply a YOLO-format dataset YAML and the initialization file used by your experiment.

```sh
python train_aerofuse.py --data /path/to/data.yaml --pretrained /path/to/yolo11n.pt --name aerofuse --epochs 120 --batch 16 --imgsz 640
```

The detector configuration is `ultralytics/cfg/models/11/ablation/yolo11n-P2-GDD-MSDA-SAFFHead.yaml`. The feature modules are in `ultralytics/nn/Addmodules/` and the regression loss is in `ultralytics/utils/loss.py`. See the project license in `LICENSE`.
