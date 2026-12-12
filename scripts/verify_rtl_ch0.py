from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

ROOT_DIR = Path(__file__).resolve().parent.parent
onnx_path = next(ROOT_DIR.rglob("mitbih_int8.onnx"))

model = onnx.load(str(onnx_path))
inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}

conv1 = next(n for n in model.graph.node if n.op_type == "QLinearConv")
x_scale = float(inits[conv1.input[1]].flatten()[0])
x_zp = int(inits[conv1.input[2]].flatten()[0])
weights = inits[conv1.input[3]].flatten()[:7].astype(np.int32)
w_scale = float(inits[conv1.input[4]].flatten()[0])
y_scale = float(inits[conv1.input[6]].flatten()[0])
y_zp = int(inits[conv1.input[7]].flatten()[0])
bias = int(inits[conv1.input[8]].flatten()[0]) if len(conv1.input) > 8 else 0

ecg_window = np.array([145, 160, 210, 240, 190, 115, 128], dtype=np.int32)
m_q16 = int(round(((x_scale * w_scale) / y_scale) * (1 << 16)))

acc = bias + int(np.sum((ecg_window - x_zp) * weights))
scaled = (acc * m_q16) >> 16
rtl_expected = int(np.clip(scaled, 0, 255))

print(f"Akümülatör (acc): {acc}")
print(f"Python Referans Çıktısı: {rtl_expected} (0x{rtl_expected:02X})")