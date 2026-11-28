// tpu_pe: one processing element of the TinyTPU systolic array.
// Each enabled cycle: acc <= acc + a_in * b_in, and a/b are passed on
// (registered) to the right/bottom neighbour. 'clear' zeroes the pass
// registers, and also the accumulator when 'clear_acc' is 1.
// No reset on purpose: datapath flops without reset are smaller.
`default_nettype none
module tpu_pe #(
    parameter DW = 4,                  // data width of A and B values (signed)
    parameter AW = 11                  // accumulator width = 2*DW + clog2(N) + 2
) (
    input  wire                 clk,
    input  wire                 en,    // 1 = do a multiply-accumulate this cycle
    input  wire                 clear,     // 1 = zero the pass registers (start of a run)
    input  wire                 clear_acc, // with clear: also zero acc (0 = keep summing)
    input  wire signed [DW-1:0] a_in,  // from the left
    input  wire signed [DW-1:0] b_in,  // from the top
    output reg  signed [DW-1:0] a_out, // to the right
    output reg  signed [DW-1:0] b_out, // to the bottom
    output reg  signed [AW-1:0] acc    // this PE's C[i][j]
);
    wire signed [2*DW-1:0] prod = a_in * b_in;   // signed x signed

    always @(posedge clk) begin
        if (clear) begin
            if (clear_acc) acc <= {AW{1'b0}};
            a_out <= {DW{1'b0}};
            b_out <= {DW{1'b0}};
        end else if (en) begin
            acc   <= acc + {{(AW-2*DW){prod[2*DW-1]}}, prod};   // explicit sign extension
            a_out <= a_in;
            b_out <= b_in;
        end
    end
endmodule
