from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "fpga_export" / "vectors"
OUT_DIR.mkdir(parents=True, exist_ok=True)
onnx_path = next(ROOT_DIR.rglob("mitbih_int8.onnx"))

model = onnx.load(str(onnx_path))
inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}

conv1 = next(n for n in model.graph.node if n.op_type == "QLinearConv")
x_scale = float(inits[conv1.input[1]].flatten()[0])
x_zp = int(inits[conv1.input[2]].flatten()[0])
weights = inits[conv1.input[3]].flatten()[:7].astype(np.int32)
w_scale = float(inits[conv1.input[4]].flatten()[0])
y_scale = float(inits[conv1.input[6]].flatten()[0])
bias = int(inits[conv1.input[8]].flatten()[0]) if len(conv1.input) > 8 else 0
m_q16 = int(round(((x_scale * w_scale) / y_scale) * (1 << 16)))

rng = np.random.default_rng(42)
num_windows = 500
windows = rng.integers(0, 256, size=(num_windows, 7), dtype=np.int32)

with open(OUT_DIR / "test_samples.mem", "w", encoding="utf-8") as f_in, \
     open(OUT_DIR / "expected_out.mem", "w", encoding="utf-8") as f_exp:
    for w in windows:
        for val in w:
            f_in.write(f"{val:02X}\n")
        acc = bias + int(np.sum((w - x_zp) * weights))
        scaled = (acc * m_q16) >> 16
        out_val = int(np.clip(scaled, 0, 255))
        f_exp.write(f"{out_val:02X}\n")

print("500 test penceresi ve referans cikti uretildi.")