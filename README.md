# MIT-BIH & 1D-CNN ONNX Statik INT8 Quantization ve Normalizasyon Benchmark

PyTorch ile eğitilen 1D-CNN EKG/Aritmi sınıflandırma modellerinin `QOperator` formatında statik **INT8** kuantizasyon performansını, çıkarım gecikmesini, SQNR değerlerini ve Z-score sinyal normalizasyonunun gerçek MIT-BIH hasta verisi üzerindeki etkisini inceleyen benchmark deposu.

## Dizin Yapısı

```text
MIT-BIH/
├── assets/                          # README görselleri ve diyagramlar
├── models/                          # Yalnızca aktif ONNX modelleri (mitbih_fp32, prep, int8)
├── fpga_export/
│   ├── weights/                     # Sentezde BRAM'e gömülen ağırlıklar ve quant_params.vh
│   │   ├── layer1_qlinearconv_weights.mem
│   │   ├── layer2_qlinearconv_weights.mem
│   │   ├── layer3_qlinearconv_weights.mem
│   │   ├── layer4_qgemm_weights.mem
│   │   └── quant_params.vh
│   └── vectors/                     # Yalnızca simülasyon için üretilen test verileri
│       ├── test_samples.mem
│       └── expected_out.mem
├── rtl/
│   ├── src/                         # Sentezlenebilir donanım modülleri
│   │   ├── conv1d_ch0_top.v
│   │   ├── conv1d_mac_core.v
│   │   └── ecg_weight_rom.v
│   └── tb/                          # Doğrulama testbench dosyaları
│       └── tb_conv1d_auto.v
├── scripts/                         # Python kuantizasyon ve doğrulama betikleri
│   ├── quantize_1dcnn.py
│   ├── onnx_to_mem.py
│   ├── export_test_vectors.py
│   ├── verify_rtl_ch0.py
│   └── real_arrhythmia_valid.py
├── .gitignore
└── README.md
```

---

## Quantization Notları

### Performans Tablosu

| Metrik | FP32 (Orijinal) | INT8 (Kuantize) |
| :--- | :---: | :---: |
| **Model Boyutu** | 17.55 KB *(+ dış ağırlık verisi)* | **152.06 KB** *(tek dosya, ~3.6x sıkıştırma)* |
| **Ortalama Gecikme** | 0.2191 ms/örnek | **0.1463 ms/örnek** |
| **Hızlanma Oranı** | 1.00x | **1.50x** |
| **SQNR (Sinyal/Gürültü)** | Sonsuz | **29.07 dB** |
| **Sınıf Tahmin Uyumu** | %100.00 | **%89.50** *(sentetik rastgele sinyal)* |

* **Mimari ve Format:** Model `QOperator` formatında statik **INT8 Quantization** ile sıkıştırıldı.
* **Hız ve Bellek Kazanımı:** Çıkarım gecikmesi `0.2191 ms`'den `0.1463 ms`'ye düşerek CPU üzerinde **1.50x hızlanma** sağlandı.
* **Sinyal Kalitesi:** **29.07 dB SQNR** değeri ile nicemleme gürültüsü güvenli sınırda tutuldu.

---

## Sinyal Normalizasyonu Etkisi (MIT-BIH Gerçek Hasta Verisi)

### 1. Z-Score Normalizasyonu Açık (`Norm = True`)

| Metrik | FP32 (Orijinal) | INT8 (Kuantize) |
| :--- | :---: | :---: |
| **Gerçek Aritmi Doğruluğu** | %99.76 | **%99.76** |
| **FP32 - INT8 Karar Uyumu** | %100.00 | **%100.00** |
| **Ortalama Gecikme** | 0.1086 ms/atım | **0.1123 ms/atım** |
| **SQNR (Sinyal/Gürültü)** | Sonsuz | **21.56 dB** |

### 2. Normalizasyon Kapalı (`Norm = False`)

| Metrik | FP32 (Orijinal) | INT8 (Kuantize) |
| :--- | :---: | :---: |
| **Gerçek Aritmi Doğruluğu** | %98.48 | **%98.64** |
| **FP32 - INT8 Karar Uyumu** | %100.00 | **%99.52** |
| **Ortalama Gecikme** | 0.1158 ms/atım | **0.1198 ms/atım** |
| **SQNR (Sinyal/Gürültü)** | Sonsuz | **13.74 dB** *(Kritik eşik altı)* |

* **Mühendislik Çıkarımı:** Sinyal normalizasyonu yapılmadığında gürültü ve genlik dalgalanmaları 8-bit kuantizasyon aralığını zorlayarak SQNR değerini kabul edilebilir minimum sınırın (**20 dB**) altına (`13.74 dB`) düşürür. Normalizasyon devredeyken ise 8-bit sıkıştırma sıfır doğruluk kaybıyla çalışır.

---

## Kuantize Model Mimarisi (`mitbih_int8.onnx` Veri Yolu)

<table>
  <tr>
    <td width="34%" valign="top" align="center">
      <img src="assets/mitbih_int8.onnx.png" alt="MIT-BIH INT8 ONNX Veri Yolu" width="240" />
    </td>
    <td width="66%" valign="top">
      <h3>Donanım Odaklı Katman Akışı</h3>
      <p>
        Bu diyagram, PyTorch ile eğitilen 1D-CNN modelinin <code>QOperator</code> formatında statik <b>INT8</b> kuantizasyon sonrası donanımda izleyeceği fiziksel veri yolunu gösterir:
      </p>
      <ul>
        <li>
          <b>1. Giriş ve Kuantizasyon (<code>1×1×360</code>):</b> Z-score normalize edilmiş 360 örneklik ECG penceresi, ilk <code>QuantizeLinear</code> düğümünde (<code>y_zero_point = 130</code>) negatif ve pozitif genlikleri koruyacak şekilde 8-bit işaretsiz tam sayıya (<code>uint8</code>) dönüştürülür.
        </li>
        <li>
          <b>2. Doğrudan Tam Sayı Konvolüsyon (<code>QLinearConv</code>):</b> 32, 64 ve 128 kanallı konvolüsyon katmanları araya FP32 dönüşümü sokmadan doğrudan 8-bit çarpma-toplama (MAC) birimleriyle çalışır. Her katmanda <code>w_scale</code> vektörleri ile kanal bazlı ölçekleme yapılır.
        </li>
        <li>
          <b>3. Gömülü ReLU ve Boyut Daraltma (<code>MaxPool</code>):</b> Çıkışlarda <code>y_zero_point = 0</code> seçildiği için negatif değerler otomatik sıfırlanır; ekstra <code>ReLU</code> devresi gerekmez. <code>MaxPool</code> katmanları sinyal uzunluğunu <code>360 → 180 → 90</code> adımlarına indirerek BRAM tüketimini düşürür.
        </li>
        <li>
          <b>4. Küresel Ortalama Havuzlama (<code>ReduceMean</code>):</b> <code>1×128×1×90</code> boyutundaki öznitelik haritası zaman ekseninde ortalanarak <code>1×128</code> vektörüne sıkıştırılır.
        </li>
        <li>
          <b>5. Sınıflandırıcı Çıkışı (<code>QGemm</code> → <code>1×2</code>):</b> Son tam bağlı katman 8-bit matris çarpımı ile Normal (<code>N</code>) ve Ventriküler Aritmi (<code>V</code>) sınıflarına ait <code>logits</code> skorlarını üretir.
        </li>
      </ul>
    </td>
  </tr>
</table>

---

---

## FPGA Donanım Sentezi (Digilent Nexys4 DDR)

Kuantize edilmiş `INT8` ağırlık matrisleri `onnx_to_mem.py` ile 2's complement hexadecimal `.mem` formatına dönüştürülmüş ve **Xilinx Vivado 2023.1** üzerinde **Artix-7 (`xc7a100tcsg324-1`)** hedef yongası için sentezlenmiştir.

### Kaynak Kullanım Özeti (`ecg_weight_rom` - Katman 1)

| Kaynak Tipi | Kullanılan | Toplam Kapasite | Kullanım Oranı |
| :--- | :---: | :---: | :---: |
| **Block RAM Tile (`RAMB18E1`)** | **0.5** (18 Kb) | 135 | **%0.37** |
| **Slice LUTs** | **0** | 63,400 | **%0.00** |
| **Slice Registers (FF)** | **0** | 126,800 | **%0.00** |
| **DSP48E1** | **0** | 240 | **%0.00** |

* **Donanım Çıkarımı:** `(* rom_style = "block" *)` direktifi ve `$readmemh` başlatması sayesinde ağırlık tabloları mantık kapısı (`LUT`) harcamadan doğrudan fiziksel Block RAM birimlerine yerleşmiştir. Tüm ağın (yaklaşık 32 KB) ağırlıkları Nexys4 DDR bellek kapasitesinin yalnızca **%6**'sını kullanır.

