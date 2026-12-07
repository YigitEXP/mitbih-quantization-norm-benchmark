import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
import wfdb

# Tek anahtar: Gerçek sinyal normalizasyonunu aç/kapat
NORMALIZE = False


class ECG1DCNN(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, stride=1, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(128, num_classes)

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


def load_mitbih_beats(records=("100", "106", "119"), window_size=360, normalize=True):
    half_w = window_size // 2
    X, y = [], []
    # N: Normal atım (0), V: Prematüre Ventriküler Kontraksiyon - Aritmi (1)
    label_map = {"N": 0, "V": 1}

    for rec in records:
        record = wfdb.rdrecord(rec, pn_dir="mitdb")
        annotation = wfdb.rdann(rec, "atr", pn_dir="mitdb")
        signal = record.p_signal[:, 0]  # MLII kanalı

        for peak, symbol in zip(annotation.sample, annotation.symbol):
            if symbol in label_map and (peak - half_w >= 0) and (peak + half_w < len(signal)):
                beat = signal[peak - half_w : peak + half_w]
                if normalize:
                    beat = (beat - np.mean(beat)) / (np.std(beat) + 1e-8)
                X.append(beat)
                y.append(label_map[symbol])

    X = np.array(X, dtype=np.float32)[:, np.newaxis, :]
    y = np.array(y, dtype=np.int64)
    return X, y


def calculate_sqnr(fp32_out: np.ndarray, int8_out: np.ndarray) -> float:
    signal_power = np.sum(fp32_out ** 2)
    noise_power = np.sum((fp32_out - int8_out) ** 2) + 1e-12
    return float(10.0 * np.log10(signal_power / noise_power))


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    print(f"MIT-BIH hasta kayıtları indiriliyor... (Z-Score Normalizasyon: {NORMALIZE})")
    X, y = load_mitbih_beats(normalize=NORMALIZE)

    indices = np.random.permutation(len(X))
    X, y = X[indices], y[indices]
    split = int(0.8 * len(X))
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]

    print(f"Toplam atım: {len(X)} | Eğitim: {len(X_train)} | Test: {len(X_test)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ECG1DCNN(num_classes=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=64,
        shuffle=True,
    )

    model.train()
    for epoch in range(8):
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

    model.eval().cpu()

    model_dir = Path(__file__).resolve().parent.parent / "models" / "mitbih"
    model_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = str(model_dir / "mitbih_fp32.onnx")
    prep_path = str(model_dir / "mitbih_prep.onnx")
    int8_path = str(model_dir / "mitbih_int8.onnx")

    dummy_input = torch.randn(1, 1, 360, dtype=torch.float32)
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

    calib_reader = ECGCalibrationReader("ecg_signal", X_train[:150])
    quantize_static(
        model_input=prep_path,
        model_output=int8_path,
        calibration_data_reader=calib_reader,
        quant_format=QuantFormat.QOperator,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )

    sess_fp32 = ort.InferenceSession(fp32_path, providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(int8_path, providers=["CPUExecutionProvider"])

    fp32_preds, int8_preds = [], []
    t0 = time.perf_counter()
    for i in range(len(X_test)):
        fp32_preds.append(sess_fp32.run(None, {"ecg_signal": X_test[i : i + 1]})[0])
    fp32_ms = ((time.perf_counter() - t0) / len(X_test)) * 1000

    t0 = time.perf_counter()
    for i in range(len(X_test)):
        int8_preds.append(sess_int8.run(None, {"ecg_signal": X_test[i : i + 1]})[0])
    int8_ms = ((time.perf_counter() - t0) / len(X_test)) * 1000

    fp32_arr = np.vstack(fp32_preds)
    int8_arr = np.vstack(int8_preds)

    fp32_acc = np.mean(np.argmax(fp32_arr, axis=1) == y_test) * 100
    int8_acc = np.mean(np.argmax(int8_arr, axis=1) == y_test) * 100
    agreement = np.mean(np.argmax(fp32_arr, axis=1) == np.argmax(int8_arr, axis=1)) * 100
    sqnr_db = calculate_sqnr(fp32_arr, int8_arr)

    print("\n" + "=" * 68)
    print(f"{'MIT-BIH Test (Norm=' + str(NORMALIZE) + ')':<30} | {'FP32':<15} | {'INT8':<15}")
    print("-" * 68)
    print(f"{'Gerçek Aritmi Doğruluğu (%)':<30} | {fp32_acc:<14.2f}% | {int8_acc:<14.2f}%")
    print(f"{'FP32 - INT8 Karar Uyumu (%)':<30} | {'100.00%':<15} | {agreement:<14.2f}%")
    print(f"{'Ortalama Gecikme (ms/atım)':<30} | {fp32_ms:<15.4f} | {int8_ms:<15.4f}")
    print(f"{'SQNR (Sinyal/Gürültü dB)':<30} | {'Sonsuz':<15} | {sqnr_db:<14.2f} dB")
    print("=" * 68)


if __name__ == "__main__":
    main()