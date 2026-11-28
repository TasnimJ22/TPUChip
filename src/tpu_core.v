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
    input  wire [1:0] shift,           // uio_in[5:4], latched on START
    input  wire       acc_en,          // uio_in[6] on START: 1 = add to previous results
    output reg  [7:0] data_out,        // uo_out
    output reg        done             // uio_out[7]
);
    localparam EXTRA = 2;                  // headroom bits: at least 4 accumulated runs
    localparam AW   = 2*DW + $clog2(N) + EXTRA;   // accumulator width
    localparam EPB  = 8 / DW;              // elements per input byte
    localparam NE   = N * N;               // elements per matrix
    localparam NB   = (NE + EPB - 1) / EPB;   // input bytes per matrix (last one padded if NE is odd)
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
    reg [1:0]    shift_q;

    // ---------------- Matrix buffers (shift registers, row-major) ----------
    // After NE values are shifted in, element e sits at bits [e*DW +: DW].
    reg [NB*EPB*DW-1:0] a_buf, b_buf;     // NB bytes; element e at bits [e*DW +: DW]
    wire cmd_ok = valid && !busy && !latch;

    always @(posedge clk) begin
        if (cmd_ok && cmd == CMD_LOAD_A) a_buf <= {data_in, a_buf[NB*8-1:8]};
        if (cmd_ok && cmd == CMD_LOAD_B) b_buf <= {data_in, b_buf[NB*8-1:8]};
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
                    .clk(clk), .en(busy), .clear(start), .clear_acc(start && !acc_en),
                    .a_in(a_bus[r][c]), .b_in(b_bus[r][c]),
                    .a_out(a_bus[r][c+1]), .b_out(b_bus[r+1][c]),
                    .acc(acc[r][c])
                );
            end
        end
    endgenerate

    // ---------------- Readout: pick one accumulator, then ReLU / shift / saturate ----------------
    // One shared post-processing unit (instead of one per PE): the accumulators hold their
    // results after compute, and READ number rd_cnt selects C[rd_cnt / N][rd_cnt % N].
    wire [AW*NE-1:0] acc_flat;
    generate
        for (r = 0; r < N; r = r + 1) begin : g_flat_r
            for (c = 0; c < N; c = c + 1) begin : g_flat_c
                assign acc_flat[(r*N + c)*AW +: AW] = acc[r][c];
            end
        end
    endgenerate

    reg  signed [AW-1:0] v0;
    integer e;
    always @(*) begin
        v0 = {AW{1'b0}};
        for (e = 0; e < NE; e = e + 1)
            if ({{(32-RW){1'b0}}, rd_cnt} == e) v0 = acc_flat[e*AW +: AW];
    end
    wire signed [AW-1:0] v1 = (relu_q && v0[AW-1]) ? {AW{1'b0}} : v0;
    wire signed [AW-1:0] v2 = v1 >>> shift_q;
    reg  [7:0] q;
    always @(*) begin
        if (relu_q)         q = (v2 > 255)  ? 8'd255 : v2[7:0];
        else if (v2 > 127)  q = 8'd127;
        else if (v2 < -128) q = 8'd128;      // -128
        else                q = v2[7:0];
    end

    always @(posedge clk)
        if (read) data_out <= q;
endmodule
