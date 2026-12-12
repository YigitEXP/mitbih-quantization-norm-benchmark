`timescale 1ns / 1ps

module tb_conv1d_auto;

    localparam NUM_TESTS = 500;

    reg        clk = 0;
    reg        rst = 1;
    reg        start = 0;
    wire [2:0] tap_addr;
    wire [7:0] feature_out;
    wire       done;

    reg [7:0] sample_mem   [0:(NUM_TESTS*7)-1];
    reg [7:0] expected_mem [0:NUM_TESTS-1];
    reg [7:0] current_sample;

    integer i;
    integer error_count = 0;

    always @(posedge clk) begin
        current_sample <= sample_mem[(i * 7) + tap_addr];
    end

    conv1d_ch0_top u_dut (
        .clk(clk),
        .rst(rst),
        .start(start),
        .sample_in(current_sample),
        .tap_addr(tap_addr),
        .feature_out(feature_out),
        .done(done)
    );

    always #5 clk = ~clk;

    initial begin
        $readmemh("test_samples.mem", sample_mem);
        $readmemh("expected_out.mem", expected_mem);

        #25 rst = 0;

        for (i = 0; i < NUM_TESTS; i = i + 1) begin
            @(posedge clk);
            start = 1;
            @(posedge clk);
            start = 0;

            wait(done == 1'b1);
            @(posedge clk);

            // --- BURAYI SEN YAZ ---
            // 1. feature_out ile expected_mem[i] degerini karsilastir.
            if (feature_out !== expected_mem[i]) begin
                $display("Test %0d failed: expected %0d, got %0d", i, expected_mem[i], feature_out);
                error_count = error_count + 1;
            end
            // 2. Esit degilse $display ile test indeksini, beklenen ve okunan degeri yazdir, error_count degerini 1 artir.
            
        end

        // --- VE BURAYI ---
        // Dongu bittiginde error_count == 0 ise "TEST PASSED (500/500)", degilse "TEST FAILED" yazdirip $finish cagir.
        if (error_count == 0) begin
            $display("TEST PASSED (%0d/%0d)", NUM_TESTS, NUM_TESTS);
        end else begin
            $display("TEST FAILED: %0d errors found", error_count);
        end

        #20 $finish;
        
    end

endmodule