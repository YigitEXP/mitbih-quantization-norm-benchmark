`timescale 1ns / 1ps

module tb_ecg_weights;

    reg clk = 0;
    reg [15:0] addr = 0;
    wire signed [7:0] w_layer1;
    wire signed [7:0] w_layer4;

    // Örnek ECG giriş örneği (INT8) ve 32-bit akümülatör
    reg signed [7:0] ecg_sample = 8'sd42;
    reg signed [31:0] mac_acc = 32'sd0;

    // Katman 1 (Conv1: 32*1*7 = 224) ve Katman 4 (Gemm: 2*128 = 256)
    ecg_weight_rom #(
        .DEPTH(224),
        .MEM_FILE("layer1_qlinearconv_weights.mem")
    ) u_rom_l1 (
        .clk(clk),
        .addr(addr),
        .weight_out(w_layer1)
    );

    ecg_weight_rom #(
        .DEPTH(256),
        .MEM_FILE("layer4_qgemm_weights.mem")
    ) u_rom_l4 (
        .clk(clk),
        .addr(addr),
        .weight_out(w_layer4)
    );

    always #5 clk = ~clk; // 100 MHz saat sinyali

    integer i;
    initial begin
        #20;
        for (i = 0; i < 10; i = i + 1) begin
            addr = i;
            @(posedge clk);
            #1;
            mac_acc = mac_acc + (w_layer1 * ecg_sample);
            $display("Adres %0d | Layer1 W: %d (0x%h) | Layer4 W: %d | MAC Acc: %d",
                     i, w_layer1, w_layer1, w_layer4, mac_acc);
        end
        #20;
        $finish;
    end

endmodule