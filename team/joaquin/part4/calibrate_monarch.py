"""INT8 calibration (python/quantize_ptq.py) with MonarchAttention in the model, so the
activation ranges are measured on the network the hardware actually runs.
Usage, from the project folder (same options as quantize_ptq.py, plus --block):
  python team/joaquin/part4/calibrate_monarch.py --block 5 \
         --checkpoint ViT_model_monarch_b5_t1_balanced12.pt --out scales_monarch_b5_balanced12
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "python"))
sys.path.insert(0, str(HERE))
import quantize_ptq              # noqa: E402
from monarch import use_monarch  # noqa: E402

block = int(sys.argv[sys.argv.index("--block") + 1])
del sys.argv[sys.argv.index("--block"):sys.argv.index("--block") + 2]
build = quantize_ptq.build_mnist_vit


def build_with_monarch():
    model = build()
    use_monarch(model, block, steps=1)
    return model


quantize_ptq.build_mnist_vit = build_with_monarch
quantize_ptq.main()
