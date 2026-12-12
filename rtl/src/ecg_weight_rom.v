`timescale 1ns / 1ps

module ecg_weight_rom #(
    parameter DEPTH = 224, // layer1 için 32*1*7 = 224 byte
    parameter MEM_FILE = "layer1_qlinearconv_weights.mem"
)(
    input  wire        clk,
    input  wire [15:0] addr,
    output reg  signed [7:0] weight_out
);

    // Vivado'yu Block RAM kullanmaya yönlendiren sentez direktifi
    (* rom_style = "block" *) reg signed [7:0] rom [0:DEPTH-1];

    initial begin
        $readmemh(MEM_FILE, rom);
    end

    always @(posedge clk) begin
        weight_out <= rom[addr];
    end

endmodule