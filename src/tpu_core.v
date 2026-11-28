// tpu_core: buffers + N x N systolic array + post-processing + control.
`default_nettype none
module tpu_core #(
    parameter N  = 2,                  // array is N x N
    parameter DW = 4                   // 4 (two values per byte) or 8 (one per byte)
) (
    input  wire       clk,
    input  wire       rst_n,
    input  wire [7:0] data_in,         // ui_in
    input  wire       valid,           // uio_in[0]
    input  wire [1:0] cmd,             // uio_in[2:1]: 0 LOAD_A, 1 LOAD_B, 2 START, 3 READ
    input  wire       relu_en,         // uio_in[3], latched on START
    input  wire [2:0] shift,           // uio_in[6:4], latched on START
    output reg  [7:0] data_out,        // uo_out
    output reg        done             // uio_out[7]
);
    localparam AW   = 2*DW + $clog2(N);    // accumulator width
    localparam EPB  = 8 / DW;              // elements per input byte
    localparam NE   = N * N;               // elements per matrix
    localparam LAST = 3*N - 3;             // last compute cycle index
    localparam CW   = $clog2(3*N) + 1;     // cycle counter width
    localparam RW   = $clog2(NE) + 1;      // read counter width

    localparam CMD_LOAD_A = 2'd0, CMD_LOAD_B = 2'd1, CMD_START = 2'd2, CMD_READ = 2'd3;

    // ---------------- Control state ----------------
    reg          busy;          // computing
    reg          latch;         // one cycle after compute: capture results
    reg [CW-1:0] t;             // compute cycle
    reg [RW-1:0] rd_cnt;        // results read so far
    reg          relu_q;
    reg [2:0]    shift_q;

    // ---------------- Matrix buffers (shift registers, row-major) ----------
    // After NE values are shifted in, element e sits at bits [e*DW +: DW].
    reg [NE*DW-1:0] a_buf, b_buf;
    wire cmd_ok = valid && !busy && !latch;

    always @(posedge clk) begin
        if (cmd_ok && cmd == CMD_LOAD_A) a_buf <= {data_in[EPB*DW-1:0], a_buf[NE*DW-1:EPB*DW]};
        if (cmd_ok && cmd == CMD_LOAD_B) b_buf <= {data_in[EPB*DW-1:0], b_buf[NE*DW-1:EPB*DW]};
    end

    // ---------------- Control ----------------

    wire start = cmd_ok && cmd == CMD_START;
    wire read  = valid && cmd == CMD_READ && done;

    always @(posedge clk) begin
        if (!rst_n) begin
            busy <= 1'b0; latch <= 1'b0; done <= 1'b0; t <= 0; rd_cnt <= 0;
        end else if (busy) begin
            t <= t + 1'b1;
            if (t == LAST) begin busy <= 1'b0; latch <= 1'b1; end
        end else if (latch) begin
            latch <= 1'b0; done <= 1'b1; rd_cnt <= 0;
        end else if (start) begin
            busy <= 1'b1; t <= 0; done <= 1'b0;
            relu_q <= relu_en; shift_q <= shift;
        end else if (read) begin
            rd_cnt <= rd_cnt + 1'b1;
            if (rd_cnt == NE - 1) done <= 1'b0;
        end
    end

    // ---------------- Skewed feed into the array edges ----------------
    // Cycle t: a_edge[i] = A[i][t-i], b_edge[j] = B[t-j][j], 0 when out of range.
    reg [N*DW-1:0] a_edge, b_edge;
    integer i, k;
    always @(*) begin
        a_edge = {N*DW{1'b0}};
        b_edge = {N*DW{1'b0}};
        if (busy) begin
            for (i = 0; i < N; i = i + 1)
                for (k = 0; k < N; k = k + 1)
                    if ({{(32-CW){1'b0}}, t} == i + k) begin
                        a_edge[i*DW +: DW] = a_buf[(i*N + k)*DW +: DW];   // A[i][k]
                        b_edge[i*DW +: DW] = b_buf[(k*N + i)*DW +: DW];   // B[k][i] -> column i
                    end
        end
    end

    // ---------------- N x N systolic array ----------------
    wire [DW-1:0] a_bus [0:N-1][0:N];     // a_bus[r][c] enters PE(r,c) from the left
    wire [DW-1:0] b_bus [0:N][0:N-1];     // b_bus[r][c] enters PE(r,c) from the top
    wire [AW-1:0] acc   [0:N-1][0:N-1];

    genvar r, c;
    generate
        for (r = 0; r < N; r = r + 1) begin : g_edge
            assign a_bus[r][0] = a_edge[r*DW +: DW];
            assign b_bus[0][r] = b_edge[r*DW +: DW];
        end
        for (r = 0; r < N; r = r + 1) begin : g_row
            for (c = 0; c < N; c = c + 1) begin : g_col
                tpu_pe #(.DW(DW), .AW(AW)) pe (
                    .clk(clk), .en(busy), .clear(start),
                    .a_in(a_bus[r][c]), .b_in(b_bus[r][c]),
                    .a_out(a_bus[r][c+1]), .b_out(b_bus[r+1][c]),
                    .acc(acc[r][c])
                );
            end
        end
    endgenerate

    // ---------------- Post-processing: ReLU, shift, saturate ----------------
    // relu on : clamp to 0..255 (UINT8); relu off: clamp to -128..127 (INT8)
    wire [NE*8-1:0] post;
    generate
        for (r = 0; r < N; r = r + 1) begin : g_post_r
            for (c = 0; c < N; c = c + 1) begin : g_post_c
                wire signed [AW-1:0] v0 = acc[r][c];
                wire signed [AW-1:0] v1 = (relu_q && v0[AW-1]) ? {AW{1'b0}} : v0;
                wire signed [AW-1:0] v2 = v1 >>> shift_q;
                reg  [7:0] q;
                always @(*) begin
                    if (relu_q)       q = (v2 > 255)  ? 8'd255 : v2[7:0];
                    else if (v2 > 127)  q = 8'd127;
                    else if (v2 < -128) q = 8'd128;      // -128
                    else                q = v2[7:0];
                end
                assign post[(r*N + c)*8 +: 8] = q;
            end
        end
    endgenerate

    // ---------------- Output shift chain ----------------
    reg [NE*8-1:0] out_chain;
    always @(posedge clk) begin
        if (latch) out_chain <= post;
        else if (read) begin
            data_out  <= out_chain[7:0];
            out_chain <= out_chain >> 8;
        end
    end
endmodule
