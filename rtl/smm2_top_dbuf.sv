//=============================================================================
// smm2_top_dbuf.sv  (Step 3b: free-flowing, 3 banks, per-wavefront tag)
// Streaming protocol:
//   start -> LOAD_B (first B) -> COMPUTE (streams tiles back-to-back).
//   In COMPUTE: A rows of tile m stream on a_ready; B rows of tile m+1
//   stream concurrently on b_ready into the next bank. When tile m's 8th
//   A row is accepted AND tile m+1's B is complete, banks roll with no
//   bubble (8 cycles/tile). DONE when no next B and pipe drained.
//   compute_bank cycles 0->1->2->0 ; active_bank output = compute_bank.
//=============================================================================
(* keep_hierarchy = "yes" *)
module smm2_top_dbuf #(
    parameter int TOP_N = 32, parameter int SMM_R = 2,
    parameter int BLOCK_N = TOP_N / (1 << SMM_R),
    parameter int TOP_G = 1 << (2*(SMM_R-1)),
    parameter int DATA_W = 16,
    parameter int TOP_MID_W = DATA_W + 1,
    parameter int SUB_IN_W = TOP_MID_W,
    parameter int SUB_MID_W = SUB_IN_W + 1,
    parameter int ACC_W = 48,
    parameter int SUB_OUT_W = ACC_W + 2,
    parameter int OUT_W = SUB_OUT_W + 2
)(
    input  logic clk, input  logic rst_n,
    input  logic start, output logic busy, output logic done,
    output logic [1:0] active_bank,
    output logic b_ready, input  logic b_valid,
    input  logic signed [4*TOP_G*BLOCK_N*DATA_W-1:0] b_row,
    output logic a_ready, input  logic a_valid,
    input  logic signed [4*TOP_G*BLOCK_N*DATA_W-1:0] a_row,
    output logic c_valid,
    output logic signed [4*TOP_G*BLOCK_N*OUT_W-1:0] c_row
);
    localparam int CNT_W = $clog2(BLOCK_N) + 1;
    localparam int ROW_IDX_W = (BLOCK_N > 1) ? $clog2(BLOCK_N) : 1;
    localparam int TOP_QUAD_ELEMS = TOP_G * BLOCK_N;
    localparam int TOP_T_BITS = TOP_QUAD_ELEMS * TOP_MID_W;
    localparam int CORE_OUT_BITS = 4 * BLOCK_N * SUB_OUT_W;
    localparam int TOP_QUAD_OUT_BITS = TOP_QUAD_ELEMS * OUT_W;

    function automatic logic [1:0] next_bank(input logic [1:0] b);
        return (b == 2'd2) ? 2'd0 : (b + 2'd1);
    endfunction

    typedef enum logic [1:0] {ST_IDLE, ST_LOAD_B, ST_COMPUTE, ST_DONE} state_e;
    state_e state, state_next;

    logic [CNT_W-1:0] b_cnt, a_cnt;
    logic [7:0] inflight;
    logic [1:0] compute_bank;
    logic [ROW_IDX_W-1:0] top_load_row_d;
    logic [1:0] tag_d1, wb_d1, wb_d2;
    logic [1:0] wb_acc;

    logic pre_a_valid, pre_b_valid, top_t_valid, top_s_valid;
    logic signed [TOP_T_BITS-1:0] top_t1,top_t2,top_t3,top_t4,top_t5,top_t6,top_t7;
    logic signed [TOP_T_BITS-1:0] top_s1,top_s2,top_s3,top_s4,top_s5,top_s6,top_s7;
    logic signed [TOP_T_BITS-1:0] top_t [7];
    logic signed [TOP_T_BITS-1:0] top_s [7];
    logic [6:0] core_load_en;
    logic [ROW_IDX_W-1:0] core_load_row [7];
    logic [6:0] core_c_valid;
    logic signed [CORE_OUT_BITS-1:0] core_c [7];
    logic q_valid, c_valid_post;
    logic signed [TOP_QUAD_OUT_BITS-1:0] c11_top,c12_top,c21_top,c22_top;

    // handshakes
    assign b_ready = ((state==ST_LOAD_B)||(state==ST_COMPUTE)) && (b_cnt < CNT_W'(BLOCK_N));
    assign a_ready = (state==ST_COMPUTE) && (a_cnt < CNT_W'(BLOCK_N));
    assign pre_b_valid = b_ready & b_valid;
    assign pre_a_valid = a_ready & a_valid;

    // write-bank select at acceptance, pipelined 2 to align with leaf write
    assign wb_acc = (state==ST_LOAD_B) ? compute_bank : next_bank(compute_bank);

    // fast rollover: 8th A accepted now AND next B complete (now or this edge)
    logic a_last, b_full, roll;
    assign a_last = pre_a_valid && (a_cnt == CNT_W'(BLOCK_N-1));
    assign b_full = (b_cnt == CNT_W'(BLOCK_N)) ||
                    (pre_b_valid && (b_cnt == CNT_W'(BLOCK_N-1)));
    assign roll   = (state==ST_COMPUTE) &&
                    ((a_last && b_full) ||
                     ((a_cnt==CNT_W'(BLOCK_N)) && (b_cnt==CNT_W'(BLOCK_N))));

    assign active_bank = compute_bank;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            b_cnt <= '0; a_cnt <= '0; inflight <= '0; compute_bank <= 2'd0;
            top_load_row_d <= '0; tag_d1 <= 2'd0; wb_d1 <= 2'd0; wb_d2 <= 2'd0;
        end else begin
            case (state)
                ST_IDLE: if (start) begin b_cnt<='0; a_cnt<='0; inflight<='0; end
                ST_LOAD_B: begin
                    if (b_cnt == CNT_W'(BLOCK_N)) b_cnt <= '0;
                    else if (pre_b_valid) b_cnt <= b_cnt + CNT_W'(1);
                end
                ST_COMPUTE: begin
                    if (roll) begin
                        compute_bank <= next_bank(compute_bank);
                        a_cnt <= '0; b_cnt <= '0;
                    end else begin
                        if (pre_b_valid) b_cnt <= b_cnt + CNT_W'(1);
                        if (pre_a_valid) a_cnt <= a_cnt + CNT_W'(1);
                    end
                end
                default: ;
            endcase
            if (pre_a_valid && !c_valid)      inflight <= inflight + 8'd1;
            else if (c_valid && !pre_a_valid) inflight <= inflight - 8'd1;
            if (pre_b_valid) top_load_row_d <= b_cnt[ROW_IDX_W-1:0];
            tag_d1 <= compute_bank;
            wb_d1  <= wb_acc;
            wb_d2  <= wb_d1;
        end
    end

    always_comb begin
        state_next = state;
        case (state)
            ST_IDLE:    if (start) state_next = ST_LOAD_B;
            ST_LOAD_B:  if (b_cnt == CNT_W'(BLOCK_N)) state_next = ST_COMPUTE;
            ST_COMPUTE: if ((a_cnt==CNT_W'(BLOCK_N)) && (b_cnt==CNT_W'(0)) &&
                            (inflight==8'd0)) state_next = ST_DONE;
            ST_DONE:    state_next = ST_IDLE;
            default:    state_next = ST_IDLE;
        endcase
    end
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) state <= ST_IDLE; else state <= state_next;

    assign busy = (state==ST_LOAD_B)||(state==ST_COMPUTE);
    assign done = (state==ST_DONE);

    strassen_pre #(.G(TOP_G),.N(BLOCK_N),.W(DATA_W),.MW(TOP_MID_W)) u_top_strassen_pre (
        .clk(clk),.rst_n(rst_n),.a_valid(pre_a_valid),.b_valid(pre_b_valid),
        .a_row(a_row),.b_row(b_row),
        .t1(top_t1),.t2(top_t2),.t3(top_t3),.t4(top_t4),.t5(top_t5),.t6(top_t6),.t7(top_t7),
        .s1(top_s1),.s2(top_s2),.s3(top_s3),.s4(top_s4),.s5(top_s5),.s6(top_s6),.s7(top_s7),
        .t_valid(top_t_valid),.s_valid(top_s_valid));

    assign top_t[0]=top_t1; assign top_t[1]=top_t2; assign top_t[2]=top_t3;
    assign top_t[3]=top_t4; assign top_t[4]=top_t5; assign top_t[5]=top_t6; assign top_t[6]=top_t7;
    assign top_s[0]=top_s1; assign top_s[1]=top_s2; assign top_s[2]=top_s3;
    assign top_s[3]=top_s4; assign top_s[4]=top_s5; assign top_s[5]=top_s6; assign top_s[6]=top_s7;

    for (genvar gi = 0; gi < 7; gi++) begin : g_smm1_cores_dbuf
        smm1_core_dbuf #(.BASE_N(BLOCK_N),.IN_W(SUB_IN_W),.MID_W(SUB_MID_W),
                         .ACC_W(ACC_W),.OUT_W(SUB_OUT_W)) u_smm1_core_dbuf (
            .clk(clk),.rst_n(rst_n),
            .b_valid(top_s_valid),.b_row_idx(top_load_row_d),.b_row(top_s[gi]),
            .a_valid(top_t_valid),.a_bank_tag(tag_d1),.load_bank(wb_d2),.a_row(top_t[gi]),
            .core_load_en(core_load_en[gi]),.core_load_row(core_load_row[gi]),
            .c_valid(core_c_valid[gi]),.c_row(core_c[gi]));
    end

    assign q_valid = &core_c_valid;

    strassen_post #(.G(TOP_G),.N(BLOCK_N),.QW(SUB_OUT_W),.CW(OUT_W)) u_top_strassen_post (
        .clk(clk),.rst_n(rst_n),.in_valid(q_valid),
        .q1(core_c[0]),.q2(core_c[1]),.q3(core_c[2]),.q4(core_c[3]),
        .q5(core_c[4]),.q6(core_c[5]),.q7(core_c[6]),
        .c11(c11_top),.c12(c12_top),.c21(c21_top),.c22(c22_top),
        .out_valid(c_valid_post));

    assign c_valid = c_valid_post & (state==ST_COMPUTE);
    assign c_row   = {c22_top, c21_top, c12_top, c11_top};
endmodule
