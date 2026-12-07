import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process


# 1. Kanal Sayısı Artırılmış 1D-CNN Mimarisi (İşlem yükü yüksek, gerçekçi derinlik)
class ECG1DCNN(nn.Module):
    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=7, stride=1, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(64, 128, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.squeeze(-1)
        return self.classifier(x)


class ECGCalibrationReader(CalibrationDataReader):
    def __init__(self, input_name: str, calibration_data: np.ndarray):
        self.input_name = input_name
        self.data = iter([{self.input_name: sample[np.newaxis, ...]} for sample in calibration_data])

    def get_next(self):
        return next(self.data, None)


def calculate_sqnr(fp32_out: np.ndarray, int8_out: np.ndarray) -> float:
    signal_power = np.sum(fp32_out ** 2)
    noise_power = np.sum((fp32_out - int8_out) ** 2) + 1e-12
    return float(10.0 * np.log10(signal_power / noise_power))


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    model = ECG1DCNN(num_classes=5).eval()
    dummy_input = torch.randn(1, 1, 360, dtype=torch.float32)

    model_dir = Path(__file__).resolve().parent.parent / "models" / "ecg_1dcnn"
    model_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = str(model_dir / "ecg_1dcnn_fp32.onnx")
    prep_path = str(model_dir / "ecg_1dcnn_prep.onnx")
    int8_path = str(model_dir / "ecg_1dcnn_int8.onnx")

    # Opset 18 ile uyarı vermeden doğrudan dışa aktarım
    torch.onnx.export(
        model,
        dummy_input,
        fp32_path,
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["ecg_signal"],
        output_names=["logits"],
    )

    quant_pre_process(fp32_path, prep_path)

    calib_samples = np.random.randn(100, 1, 360).astype(np.float32)
    calib_reader = ECGCalibrationReader("ecg_signal", calib_samples)

    # QOperator formatı: CPU üzerinde araya FP32 dönüşümü sokmadan doğrudan INT8 çekirdeklerini (QLinearConv) çalıştırır
    quantize_static(
        model_input=prep_path,
        model_output=int8_path,
        calibration_data_reader=calib_reader,
        quant_format=QuantFormat.QOperator,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )

    test_signals = np.random.randn(1000, 1, 1, 360).astype(np.float32)

    sess_fp32 = ort.InferenceSession(fp32_path, providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(int8_path, providers=["CPUExecutionProvider"])

    for _ in range(20):
        sess_fp32.run(None, {"ecg_signal": test_signals[0]})
        sess_int8.run(None, {"ecg_signal": test_signals[0]})

    fp32_outputs = []
    t0 = time.perf_counter()
    for sig in test_signals:
        fp32_outputs.append(sess_fp32.run(None, {"ecg_signal": sig})[0])
    fp32_latency_ms = ((time.perf_counter() - t0) / len(test_signals)) * 1000

    int8_outputs = []
    t0 = time.perf_counter()
    for sig in test_signals:
        int8_outputs.append(sess_int8.run(None, {"ecg_signal": sig})[0])
    int8_latency_ms = ((time.perf_counter() - t0) / len(test_signals)) * 1000

    fp32_arr = np.vstack(fp32_outputs)
    int8_arr = np.vstack(int8_outputs)

    sqnr_db = calculate_sqnr(fp32_arr, int8_arr)
    agreement = np.mean(np.argmax(fp32_arr, axis=1) == np.argmax(int8_arr, axis=1)) * 100
    fp32_kb = os.path.getsize(fp32_path) / 1024
    int8_kb = os.path.getsize(int8_path) / 1024

    print(f"{'Metrik':<28} | {'FP32 (Orijinal)':<15} | {'INT8 (Kuantize)':<15}")
    print("-" * 65)
    print(f"{'Model Boyutu (KB)':<28} | {fp32_kb:<15.2f} | {int8_kb:<15.2f}")
    print(f"{'Ortalama Gecikme (ms/örnek)':<28} | {fp32_latency_ms:<15.4f} | {int8_latency_ms:<15.4f}")
    print(f"{'Hızlanma Oranı':<28} | {'1.00x':<15} | {fp32_latency_ms / int8_latency_ms:<14.2f}x")
    print(f"{'SQNR (Sinyal/Gürültü dB)':<28} | {'Sonsuz':<15} | {sqnr_db:<14.2f} dB")
    print(f"{'Sınıf Tahmin Uyumu (%)':<28} | {'100.00%':<15} | {agreement:<14.2f}%")


if __name__ == "__main__":
    main()