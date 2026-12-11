//=============================================================================
// mm_ws_systolic_dbuf.sv  (Step 3b)
// 3 weight banks + per-wavefront bank tag.
//   a_bank : 2-bit tag travelling WITH a_valid (selects read bank per row)
//   b_bank : 2-bit write bank, valid with load_en (already pipelined by top)
//   c_valid still X+1 cycles after a_valid.
//=============================================================================
(* keep_hierarchy = "yes" *)
module mm_ws_systolic_dbuf #(
    parameter int X = 8, parameter int Y = 8,
    parameter int A_W = 18, parameter int B_W = 18, parameter int ACC_W = 48
)(
    input  logic                        clk,
    input  logic                        rst_n,
    input  logic [1:0]                  a_bank,
    input  logic [1:0]                  b_bank,
    input  logic                        load_en,
    input  logic [$clog2(X)-1:0]        load_row,
    input  logic signed [Y*B_W-1:0]     b_row,
    input  logic                        a_valid,
    input  logic signed [X*A_W-1:0]     a_row,
    output logic                        c_valid,
    output logic signed [Y*ACC_W-1:0]   c_row
);
    logic signed [B_W-1:0] b [3][X][Y];
    always_ff @(posedge clk)
        if (load_en)
            for (int j = 0; j < Y; j++)
                b[b_bank][load_row][j] <= $signed(b_row[j*B_W +: B_W]);

    logic signed [A_W-1:0] a_in [X];
    always_comb
        for (int k = 0; k < X; k++) a_in[k] = $signed(a_row[k*A_W +: A_W]);

    logic signed [A_W-1:0] a_aligned [X];
    for (genvar k = 0; k < X; k++) begin : g_skew
        logic signed [A_W-1:0] sr [k+1];
        always_ff @(posedge clk or negedge rst_n) begin
            if (!rst_n) begin
                for (int d = 0; d <= k; d++) sr[d] <= '0;
            end else begin
                sr[0] <= a_valid ? a_in[k] : '0;
                for (int d = 1; d <= k; d++) sr[d] <= sr[d-1];
            end
        end
        assign a_aligned[k] = sr[k];
    end

    logic [X:0] v_skew;
    logic [1:0] bk [X+1];                 // bank tag pipeline, mirrors v_skew
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v_skew <= '0;
            for (int d = 0; d <= X; d++) bk[d] <= 2'd0;
        end else begin
            v_skew[0] <= a_valid;
            bk[0]     <= a_bank;
            for (int d = 1; d <= X; d++) begin
                v_skew[d] <= v_skew[d-1];
                bk[d]     <= bk[d-1];
            end
        end
    end

    logic signed [A_W-1:0] a_gated [X];
    for (genvar k = 0; k < X; k++) begin : g_gate
        assign a_gated[k] = v_skew[k] ? a_aligned[k] : '0;
    end

    logic signed [ACC_W-1:0] p [X+1][Y];
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int s = 0; s <= X; s++)
                for (int j = 0; j < Y; j++) p[s][j] <= '0;
        end else begin
            for (int j = 0; j < Y; j++) p[0][j] <= '0;
            for (int k = 0; k < X; k++)
                for (int j = 0; j < Y; j++)
                    p[k+1][j] <= p[k][j]
                               + (a_gated[k] * $signed(b[bk[k]][k][j]));
        end
    end

    assign c_valid = v_skew[X];
    for (genvar gj = 0; gj < Y; gj++) begin : g_c_out
        assign c_row[gj*ACC_W +: ACC_W] = p[X][gj];
    end
endmodule




