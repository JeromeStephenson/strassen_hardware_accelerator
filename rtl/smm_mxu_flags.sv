`timescale 1ns/1ps
//=============================================================================
// smm_mxu_flags.sv : Info-flag wrapper around the verified 3b SMM2 core.
//   info bus: [0]valid [1]new_tile_k [2]first_tile_k [3]last_tile_k
//             [4]last_elm [5]last_tile_n_elm [6]last_w
//   c_info = a_info delayed by INFO_LAT, gated on acceptance (gap-safe).
//=============================================================================
module smm_mxu_flags #(
    parameter int TOP_N=32, SMM_R=2, BLOCK_N=8, TOP_G=4, DATA_W=16,
    parameter int ACC_W=48, SUB_OUT_W=ACC_W+2, OUT_W=SUB_OUT_W+2,
    parameter int IN_BITS = 4*TOP_G*BLOCK_N*DATA_W,   // 2048
    parameter int OT_BITS = 4*TOP_G*BLOCK_N*OUT_W,    // 6656
    parameter int INFO_LAT = 15,                      // measured a_valid->c_valid
    parameter int IW = 7
)(
    input  logic clk, rst_n,
    input  logic [IW-1:0]            a_info,
    input  logic signed [IN_BITS-1:0] a_row,
    input  logic [IW-1:0]            b_info,
    input  logic signed [IN_BITS-1:0] b_row,
    output logic [IW-1:0]            c_info,
    output logic signed [OT_BITS-1:0] c_row,
    output logic c_valid,
    output logic a_ready, b_ready, busy, done
);
    wire start = b_info[0] && !busy && !done;
    wire [1:0] active_bank;

    smm2_top_dbuf #(.TOP_N(TOP_N),.SMM_R(SMM_R),.BLOCK_N(BLOCK_N),.TOP_G(TOP_G),
                    .DATA_W(DATA_W),.ACC_W(ACC_W)) u_core (
        .clk(clk),.rst_n(rst_n),.start(start),.busy(busy),.done(done),
        .active_bank(active_bank),
        .b_ready(b_ready),.b_valid(b_info[0]),.b_row(b_row),
        .a_ready(a_ready),.a_valid(a_info[0]),.a_row(a_row),
        .c_valid(c_valid),.c_row(c_row));

    wire a_accept = a_ready & a_info[0];

    logic [IW-1:0] info_pipe [INFO_LAT];
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i=0;i<INFO_LAT;i++) info_pipe[i] <= '0;
        end else begin
            info_pipe[0] <= a_accept ? a_info : '0;
            for (int i=1;i<INFO_LAT;i++) info_pipe[i] <= info_pipe[i-1];
        end
    end
    assign c_info = info_pipe[INFO_LAT-1];
endmodule
