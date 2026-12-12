import os
from pathlib import Path
import onnx
from onnx import numpy_helper

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT_DIR / "fpga_export" / "weights"


def find_onnx_model(filename: str = "mitbih_int8.onnx") -> Path:
    matches = list(ROOT_DIR.rglob(filename))
    if not matches:
        raise FileNotFoundError(
            f"'{filename}' dosyası {ROOT_DIR} altında bulunamadı. "
            "Önce 'real_arrhythmia_valid.py' betiğini çalıştırın."
        )
    return matches[0]


def to_hex_2s_complement(val: int) -> str:
    return f"{int(val) & 0xFF:02X}"


def fmt_sv_signed(bits: int, val: int) -> str:
    return f"-{bits}'sd{abs(val)}" if val < 0 else f"{bits}'sd{val}"


def export_onnx_to_fpga_mem(onnx_path: Path | None = None, out_dir: Path = DEFAULT_OUT):
    target_onnx = onnx_path or find_onnx_model()
    os.makedirs(out_dir, exist_ok=True)
    model = onnx.load(str(target_onnx))
    initializers = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}

    layer_idx = 1
    scales_report = []

    for node in model.graph.node:
        if node.op_type in ("QLinearConv", "QGemm"):
            w_name = node.input[3]
            y_scale_name = node.input[6]
            y_zp_name = node.input[7]

            weights = initializers[w_name].flatten()
            y_scale = float(initializers[y_scale_name].flatten()[0])
            y_zp = int(initializers[y_zp_name].flatten()[0])

            tag = f"layer{layer_idx}_{node.op_type.lower()}"
            mem_file = out_dir / f"{tag}_weights.mem"

            with open(mem_file, "w", encoding="utf-8") as f:
                f.write(f"// {node.op_type} | Shape: {initializers[w_name].shape} | Count: {len(weights)}\n")
                for w in weights:
                    f.write(to_hex_2s_complement(w) + "\n")

            scales_report.append((tag, initializers[w_name].shape, len(weights), y_scale, y_zp))
            layer_idx += 1

    # C baslik dosyasi
    header_path = out_dir / "quant_params.h"
    with open(header_path, "w", encoding="utf-8") as f:
        f.write("// Otomatik uretilen INT8 Donanim Olcekleme Sabitleri\n")
        f.write("#ifndef QUANT_PARAMS_H\n#define QUANT_PARAMS_H\n\n")
        for tag, shape, count, y_s, y_z in scales_report:
            f.write(f"#define {tag.upper()}_OUT_ZERO_POINT {y_z}\n")
            f.write(f"#define {tag.upper()}_OUT_SCALE_Q16  {int(round(y_s * (1 << 16)))}\n\n")
        f.write("#endif\n")

    # Verilog baslik dosyasi (Katman 1 - Kanal 0)
    conv1_node = next(n for n in model.graph.node if n.op_type == "QLinearConv")
    x_scale = float(initializers[conv1_node.input[1]].flatten()[0])
    x_zp = int(initializers[conv1_node.input[2]].flatten()[0])
    w_scale_ch0 = float(initializers[conv1_node.input[4]].flatten()[0])
    y_scale = float(initializers[conv1_node.input[6]].flatten()[0])
    y_zp = int(initializers[conv1_node.input[7]].flatten()[0])
    bias_ch0 = int(initializers[conv1_node.input[8]].flatten()[0]) if len(conv1_node.input) > 8 else 0

    m_q16 = int(round(((x_scale * w_scale_ch0) / y_scale) * (1 << 16)))

    vh_path = out_dir / "quant_params.vh"
    with open(vh_path, "w", encoding="utf-8") as f:
        f.write("// Otomatik uretilen Verilog sabitleri (Katman 1 - Kanal 0)\n")
        f.write(f"`define CONV1_X_ZERO_POINT {fmt_sv_signed(9, x_zp)}\n")
        f.write(f"`define CONV1_Y_ZERO_POINT 8'd{y_zp}\n")
        f.write(f"`define CONV1_CH0_M_Q16    {fmt_sv_signed(32, m_q16)}\n")
        f.write(f"`define CONV1_CH0_BIAS     {fmt_sv_signed(32, bias_ch0)}\n")

    print(f"Guncellendi: {vh_path}")


if __name__ == "__main__":
    export_onnx_to_fpga_mem()