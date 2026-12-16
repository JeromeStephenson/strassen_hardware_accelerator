pip install torch torchvision numpy cocotb            # verilator >= 5 on PATH
mkdir -p rtl && cp *.sv rtl/                          # your merged sources, split

python -m smmx.selftest                               # register model: lat/period/banks/data
python sweep_resnet18.py --finetune 30 --device cuda  # real weights (once) -> ckpt
python validate_resnet18.py --ckpt cifar10_resnet18.pth --images 100 --mode live --gap 0.25
python sweep_resnet18.py --ckpt cifar10_resnet18.pth --images 10000 --device cuda --batch 128
