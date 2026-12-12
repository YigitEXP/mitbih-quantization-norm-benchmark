`timescale 1ns / 1ps
`include "quant_params.vh"

module conv1d_mac_core (
    input  wire               clk,
    input  wire               rst,
    input  wire               start,
    input  wire [7:0]         sample_in,
    input  wire signed [7:0]  weight_in,
    output reg  [2:0]         tap_addr,
    output reg  [7:0]         feature_out,
    output reg                done
);

    localparam [1:0] S_IDLE     = 2'd0,
                     S_PREFETCH = 2'd1,
                     S_MAC_RUN  = 2'd2,
                     S_REQUANT  = 2'd3;

    reg [1:0]         state;
    reg [2:0]         mac_cnt;
    reg signed [31:0] acc;

    wire signed [8:0] x_diff = $signed({1'b0, sample_in}) - `CONV1_X_ZERO_POINT;

    (* use_dsp = "yes" *) wire signed [16:0] prod      = x_diff * weight_in;
    (* use_dsp = "yes" *) wire signed [63:0] scaled_64 = (acc * `CONV1_CH0_M_Q16) >>> 16;

    always @(posedge clk) begin
        if (rst) begin
            state       <= S_IDLE;
            tap_addr    <= 3'd0;
            mac_cnt     <= 3'd0;
            acc         <= 32'sd0;
            feature_out <= 8'd0;
            done        <= 1'b0;
        end else begin
            done <= 1'b0;

            case (state)
                S_IDLE: begin
                    tap_addr <= 3'd0;
                    mac_cnt  <= 3'd0;
                    if (start) begin
                        acc   <= `CONV1_CH0_BIAS;
                        state <= S_PREFETCH;
                    end
                end

                S_PREFETCH: begin
                    tap_addr <= 3'd1;
                    state    <= S_MAC_RUN;
                end

                S_MAC_RUN: begin
                    acc <= acc + prod;
                    if (mac_cnt == 3'd6) begin
                        state <= S_REQUANT;
                    end else begin
                        mac_cnt  <= mac_cnt + 3'd1;
                        if (tap_addr < 3'd6)
                            tap_addr <= tap_addr + 3'd1;
                    end
                end

                S_REQUANT: begin
                    if (scaled_64 < 64'sd0)
                        feature_out <= 8'd0;
                    else if (scaled_64 > 64'sd255)
                        feature_out <= 8'd255;
                    else
                        feature_out <= scaled_64[7:0];

                    done  <= 1'b1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule