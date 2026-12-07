import os
from pathlib import Path
import onnx
from onnx import numpy_helper

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT_DIR / "fpga_export"


def find_onnx_model(filename: str = "mitbih_int8.onnx") -> Path:
    matches = list(ROOT_DIR.rglob(filename))
    if not matches:
        raise FileNotFoundError(
            f"'{filename}' dosyası {ROOT_DIR} altında bulunamadı. "
            "Önce 'real_arrhythmia_valid.py' betiğini çalıştırarak modeli üretin."
        )
    return matches[0]


def to_hex_2s_complement(val: int) -> str:
    """8-bit işaretli tam sayıyı (-128..127) Verilog $readmemh için 2 haneli hex'e çevirir."""
    return f"{int(val) & 0xFF:02X}"


def export_onnx_to_fpga_mem(onnx_path: Path | None = None, out_dir: Path = DEFAULT_OUT):
    target_onnx = onnx_path or find_onnx_model()
    print(f"Model bulundu: {target_onnx}\n")

    os.makedirs(out_dir, exist_ok=True)
    model = onnx.load(str(target_onnx))
    initializers = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}

    layer_idx = 1
    scales_report = []

    for node in model.graph.node:
        if node.op_type in ("QLinearConv", "QGemm"):
            w_name = node.input[3]
            w_scale_name = node.input[4]
            y_scale_name = node.input[6]
            y_zp_name = node.input[7]

            weights = initializers[w_name].flatten()
            w_scale = initializers[w_scale_name].flatten()
            y_scale = float(initializers[y_scale_name].flatten()[0])
            y_zp = int(initializers[y_zp_name].flatten()[0])

            tag = f"layer{layer_idx}_{node.op_type.lower()}"
            mem_file = out_dir / f"{tag}_weights.mem"

            with open(mem_file, "w", encoding="utf-8") as f:
                f.write(f"// {node.op_type} | Shape: {initializers[w_name].shape} | Count: {len(weights)}\n")
                for w in weights:
                    f.write(to_hex_2s_complement(w) + "\n")

            q16_multipliers = [int(round(float(s) * (1 << 16))) for s in w_scale]
            scales_report.append((tag, initializers[w_name].shape, len(weights), y_scale, y_zp, q16_multipliers[:4]))
            layer_idx += 1

    header_path = out_dir / "quant_params.h"
    with open(header_path, "w", encoding="utf-8") as f:
        f.write("// Otomatik uretilen INT8 Donanim Olcekleme Sabitleri (Q16 Fixed-Point)\n")
        f.write("#ifndef QUANT_PARAMS_H\n#define QUANT_PARAMS_H\n\n")
        for tag, shape, count, y_s, y_z, _ in scales_report:
            f.write(f"// {tag}: Shape={shape}, Parametre={count}\n")
            f.write(f"#define {tag.upper()}_OUT_ZERO_POINT {y_z}\n")
            f.write(f"#define {tag.upper()}_OUT_SCALE_Q16  {int(round(y_s * (1 << 16)))}\n\n")
        f.write("#endif // QUANT_PARAMS_H\n")

    print(f"{'Katman':<22} | {'Boyut':<16} | {'Parametre':<10} | {'BRAM (Byte)':<12}")
    print("-" * 68)
    total_bytes = 0
    for tag, shape, count, _, _, _ in scales_report:
        total_bytes += count
        print(f"{tag:<22} | {str(shape):<16} | {count:<10} | {count:<12}")
    print("-" * 68)
    print(f"Toplam FPGA BRAM Ağırlık Ayak İzi: {total_bytes} Byte ({total_bytes / 1024:.2f} KB)")


if __name__ == "__main__":
    export_onnx_to_fpga_mem()