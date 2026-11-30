# AeroFuse

AeroFuse is a multiscale detector for small aerial objects. Its detection pyramid combines GDD, residual MSDA and SAFFHead at strides 4, 8 and 16. The training code includes the size-relative regression loss.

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

## Training

Supply a YOLO-format dataset YAML and the initialization file used by your experiment.

```sh
python train_aerofuse.py --data /path/to/data.yaml --pretrained /path/to/yolo11n.pt --name aerofuse --epochs 120 --batch 16 --imgsz 640
```

The detector configuration is `ultralytics/cfg/models/11/ablation/yolo11n-P2-GDD-MSDA-SAFFHead.yaml`. The feature modules are in `ultralytics/nn/Addmodules/` and the regression loss is in `ultralytics/utils/loss.py`. See the project license in `LICENSE`.
