`timescale 1ns / 1ps

module conv1d_ch0_top (
    input  wire       clk,
    input  wire       rst,
    input  wire       start,
    input  wire [7:0] sample_in,
    output wire [2:0] tap_addr,
    output wire [7:0] feature_out,
    output wire       done
);

    wire signed [7:0] weight_bus;

    ecg_weight_rom #(
        .DEPTH(224),
        .MEM_FILE("layer1_qlinearconv_weights.mem")
    ) u_weight_rom (
        .clk(clk),
        .addr({13'd0, tap_addr}),
        .weight_out(weight_bus)
    );

    conv1d_mac_core u_mac_core (
        .clk(clk),
        .rst(rst),
        .start(start),
        .sample_in(sample_in),
        .weight_in(weight_bus),
        .tap_addr(tap_addr),
        .feature_out(feature_out),
        .done(done)
    );

endmodule