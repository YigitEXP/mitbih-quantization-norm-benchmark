// Otomatik uretilen INT8 Donanim Olcekleme Sabitleri (Q16 Fixed-Point)
#ifndef QUANT_PARAMS_H
#define QUANT_PARAMS_H

// layer1_qlinearconv: Shape=(32, 1, 7), Parametre=224
#define LAYER1_QLINEARCONV_OUT_ZERO_POINT 0
#define LAYER1_QLINEARCONV_OUT_SCALE_Q16  899

// layer2_qlinearconv: Shape=(64, 32, 5), Parametre=10240
#define LAYER2_QLINEARCONV_OUT_ZERO_POINT 0
#define LAYER2_QLINEARCONV_OUT_SCALE_Q16  2603

// layer3_qlinearconv: Shape=(128, 64, 3), Parametre=24576
#define LAYER3_QLINEARCONV_OUT_ZERO_POINT 0
#define LAYER3_QLINEARCONV_OUT_SCALE_Q16  7805

// layer4_qgemm: Shape=(2, 128), Parametre=256
#define LAYER4_QGEMM_OUT_ZERO_POINT 0
#define LAYER4_QGEMM_OUT_SCALE_Q16  -171376640

#endif // QUANT_PARAMS_H
