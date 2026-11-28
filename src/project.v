/*
 * TinyTPU: a tiny systolic-array matrix-multiply accelerator.
 * Team "Latch Me If You Can". SPDX-License-Identifier: Apache-2.0
 */
`default_nettype none
/* verilator lint_off DECLFILENAME */
module tt_um_latchme_tinytpu (
    input  wire [7:0] ui_in,    // data in (one INT8 value, or two INT4 values, low nibble first)
    output wire [7:0] uo_out,   // result byte during READ
    input  wire [7:0] uio_in,   // [0] valid, [2:1] cmd, [3] relu_en, [5:4] shift, [6] accumulate
    output wire [7:0] uio_out,  // [7] done
    output wire [7:0] uio_oe,   // only bit 7 is an output
    input  wire       ena,      // always 1 when the design is powered
    input  wire       clk,
    input  wire       rst_n     // active-low reset
);
    wire       done;
    wire [7:0] data_out;

    tpu_core #(.N(3), .DW(4)) core (
        .clk(clk), .rst_n(rst_n),
        .data_in(ui_in),
        .valid(uio_in[0]), .cmd(uio_in[2:1]),
        .relu_en(uio_in[3]), .shift(uio_in[5:4]), .acc_en(uio_in[6]),
        .data_out(data_out), .done(done)
    );

    assign uo_out  = data_out;
    assign uio_out = {done, 7'b0};
    assign uio_oe  = 8'b1000_0000;

    wire _unused = &{ena, uio_in[7], 1'b0};
endmodule
