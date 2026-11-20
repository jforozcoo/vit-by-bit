`include "fixed_params.vh"

// One pre-norm encoder block with token-serial compute units and a head-serial attention
// engine:
//   x   = x + Attention(LayerNorm1(x))
//   out = x + FC2(GELU(FC1(LayerNorm2(x))))
//
// The block holds one image at a time and steps through a state machine. Every matrix
// multiplication streams the T = 50 tokens through a compute unit, one token row per unit
// per cycle; the cheap element-wise steps take a single cycle for the whole matrix:
//
//   state  computes                                                 cycles
//   IDLE   accept the image (x, head mask)                          1
//   LN1    LayerNorm1                                               1
//   H1     Q_h, K_h, V_h: the 16 channels of head h        |        ceil(50 / LIN_UNITS)
//   H2     S_h = Q_h * K_h^T / sqrt(16), one query row/cycle|        50
//   H3     subtract the row maximum                         |  per   1
//   H4     exp lookup and row sum                           |  kept  1
//   H5     divide -> probabilities P_h                      |  head  1
//   H6     context_h = P_h * V_h, one row per cycle,       |        50
//          written to context channels 16h .. 16h+15        |
//   RES1   residual 1: x + context                                  1
//   LN2    LayerNorm2                                               1
//   FC1    FC1 (64 -> 128)                                          ceil(50 / LIN_UNITS)
//   GELU   GELU                                                     1
//   FC2    FC2 (128 -> 64)                                          ceil(50 / LIN_UNITS)
//   RES2   residual 2                                               1
//   DONE   hold y until the next stage takes it                     1 (or more, while
//                                                                     the next stage is busy)
//
// Linear layers (Q/K/V, FC1, FC2) use LIN_UNITS linear units (linear_row_unit.sv): one in
// the 16-bit build, four in the LINEAR_INT8 build (see fixed_params.vh), so a linear layer
// takes 50 or 13 cycles. The Q/K/V units compute only the 16 channels of the current head,
// so H1 runs once per kept head. Q*K^T and P*V multiply activations by activations; they
// are not quantized and use one unit in both builds. In the 16-bit build Q and K keep their
// full-precision Q8.24 sums for Q*K^T; in the INT8 build they are Q4.12 values.
//
// Head pruning: H1 .. H6 run only for the heads head_mask keeps, in increasing order. A
// pruned head is never visited: none of its projections, scores, softmax or context is
// computed, it costs no cycles, and its 16 context channels stay zero. A block whose heads
// are all pruned goes from LN1 straight to RES1.
//
// Occupancy per image (cycles from accepting one image to accepting the next, when the next
// stage is ready): 7 + 2 x ceil(50 / LIN_UNITS) + kept_heads x (103 + ceil(50 / LIN_UNITS)).
//   16-bit build: 107 + 153 x kept_heads
//   INT8 build:    33 + 116 x kept_heads
//
// Handshake: an image is accepted when in_valid && in_ready (in_ready is high only in IDLE)
// and passed on when out_valid && out_ready. head_mask is sampled when the image is
// accepted, so changing it never affects an image that is already in the block.
//
// There is no output projection after attention: the concatenated head outputs are added
// to the residual directly.
//
// MONARCH_ATTN build (Part 4): states H2 .. H6 are replaced by one-step MonarchAttention
// (Yaras et al., arXiv 2505.18698), the same arithmetic as FixedPointViT.monarch_attention
// in python/vit_fixed.py. The T tokens form MM = T / MB blocks of MB = MON_B consecutive
// tokens: token t = k * MB + j is position j of block k. The 50 x 50 attention matrix is never
// formed; the query of token (l, j) attends with weight L[l, j, k] * R[k, j, i] to token (k, i).
//
//   state  computes                                                   cycles  multipliers
//   M1     R scores score(q[k, j], K[k, i]), one position j per cycle    MB     800 (as H2)
//   M2-M4  softmax over the MB keys of each block -> R                   3      -
//   M5     al = R K >> 12, y = R V >> 12, cl = sum p ln p, one j/cycle   MB     800 + 800
//   M6     L scores score(q[l, j], al[k, j]) - cl[k, j], one block l/cyc MM     800 (as H2)
//   M7-M9  softmax over the MM blocks -> L                               3      -
//   M10    context = L y >> 12, one block l of queries per cycle         MM     800 (as H6)
//
// All these multiplications run on two shared 800-lane arrays (see "MonarchAttention units"):
// array A with 64-bit operands replaces the H2 unit, array B with 16-bit operands the H6 unit,
// so the attention engine keeps exactly the multipliers of the original design. The softmax steps work
// on 250 (R) and 500 (L) values instead of 2500, and the p ln p lookup (xlogx_lut.vh) needs
// 50 table reads per cycle. Per kept head: 2 x (MB + MM) + 6 cycles, 36 for MB = 5,
// instead of 103.
//
// ATT_INT8 build (with MONARCH_ATTN and LINEAR_INT8): every attention product has 8-bit
// operands (vit_fixed.FixedPointViT.monarch_attention_int8). Counting an 8-bit multiplier as
// a quarter of a 16-bit one, the two arrays become 3200 int8 lanes each, and M1, M5, M6, M10
// handle 4 positions or blocks per cycle: 2 x (ceil(MB/4) + ceil(MM/4)) + 6 cycles per head,
// 16 for MB = 5. Q, K, V are converted to int8 in H1 with per-head multipliers (att8_flat).
module transformer_block_head_serial (
    input  logic clk,
    input  logic rst,

    input  logic                         in_valid,
    output logic                         in_ready,
    input  logic [15:0]                  in_image_id,
    input  logic signed [`MAT_T_D_W-1:0] x_flat,

    // 16-bit weights and biases (biases and LayerNorm parameters are used in both builds).
    input  signed [`VEC_D_W-1:0]   n1w_flat,
    input  signed [`VEC_D_W-1:0]   n1b_flat,
    input  signed [`W_D_D_W-1:0]   wq_flat,
    input  signed [`VEC_D_W-1:0]   bq_flat,
    input  signed [`W_D_D_W-1:0]   wk_flat,
    input  signed [`VEC_D_W-1:0]   bk_flat,
    input  signed [`W_D_D_W-1:0]   wv_flat,
    input  signed [`VEC_D_W-1:0]   bv_flat,
    input  signed [`VEC_D_W-1:0]   n2w_flat,
    input  signed [`VEC_D_W-1:0]   n2b_flat,
    input  signed [`W_DFF_D_W-1:0] fc1_w_flat,
    input  signed [`VEC_DFF_W-1:0] fc1_b_flat,
    input  signed [`W_D_DFF_W-1:0] fc2_w_flat,
    input  signed [`VEC_D_W-1:0]   fc2_b_flat,

    // INT8 parameters of the linear layers (used only in the LINEAR_INT8 build).
    input  signed [`W8_D_D_W-1:0]   wq8_flat,
    input  signed [`W8_D_D_W-1:0]   wk8_flat,
    input  signed [`W8_D_D_W-1:0]   wv8_flat,
    input  signed [`W8_DFF_D_W-1:0] fc1_w8_flat,
    input  signed [`W8_D_DFF_W-1:0] fc2_w8_flat,
    input  logic [31:0]             xm_q, xm_k, xm_v, xm_fc1, xm_fc2,
    input  logic [`MULT_D_W-1:0]    ym_q_flat, ym_k_flat, ym_v_flat, ym_fc2_flat,
    input  logic [`MULT_DFF_W-1:0]  ym_fc1_flat,
    // INT8 attention multipliers (used only in the ATT_INT8 build).
    input  logic [`ATT8_W-1:0]      att8_flat,

    input  logic [`HEADS-1:0]      head_mask,

    output logic                         out_valid,
    input  logic                         out_ready,
    output logic [15:0]                  out_image_id,
    output logic signed [`MAT_T_D_W-1:0] y_flat,

    // High while an image is in the block.
    output logic                         busy
);

    // Bus widths for one head: Q_h and K_h at full 64-bit accumulator precision, scores
    // 32 bit, softmax intermediates 16 bit, row sums 32 bit.
    localparam int HQ_W   = `T * `HEAD_DIM * 64;
    localparam int HV_W   = `T * `HEAD_DIM * `WIDTH;
    localparam int HS_W   = `T * `T * `SCORE_WIDTH;
    localparam int HA_W   = `T * `T * `WIDTH;
    localparam int HSUM_W = `T * 32;
    // A head index, plus the value HEADS meaning "no further head".
    localparam int HIDX_W = $clog2(`HEADS + 1);
    localparam int U = `LIN_UNITS;

    `include "fixed_math.vh"
    `include "exp_lut.vh"

    typedef enum logic [4:0] {
        S_IDLE, S_LN1,
        S_H1_QKV, S_H2_SCORE, S_H3_CENTER, S_H4_EXP, S_H5_PROB, S_H6_PV,
        S_M1_RSCORE, S_M2_RCENTER, S_M3_REXP, S_M4_RPROB, S_M5_ALY,
        S_M6_LSCORE, S_M7_LCENTER, S_M8_LEXP, S_M9_LPROB, S_M10_CTX,
        S_RES1, S_LN2, S_FC1, S_GELU, S_FC2, S_RES2, S_DONE
    } state_t;

`ifdef MONARCH_ATTN
    `include "xlogx_lut.vh"
    localparam int MB = `MON_B;          // tokens per block
    localparam int MM = `T / `MON_B;     // blocks
    // First attention state after H1.
    localparam state_t S_ATT_FIRST = S_M1_RSCORE;
`else
    localparam state_t S_ATT_FIRST = S_H2_SCORE;
`endif

    // Lowest kept head with index >= first, or HEADS when there is none.
    function automatic logic [HIDX_W-1:0] next_kept_head(input logic [`HEADS-1:0] mask,
                                                         input int first);
        next_kept_head = HIDX_W'(`HEADS);
        for (int h = `HEADS - 1; h >= first; h = h - 1)
            if (mask[h])
                next_kept_head = HIDX_W'(h);
    endfunction

    state_t state;
    logic [6:0] tok;                    // first token row of the current cycle
    logic [HIDX_W-1:0] h_cur;           // head processed by H1 .. H6
    logic [HIDX_W-1:0] first_head;      // first kept head of the image in the block
    logic [HIDX_W-1:0] next_head;       // kept head after h_cur
    logic [`HEADS-1:0] mask_r;          // head_mask of the image in the block
    logic [15:0] image_id_r;

    logic signed [`MAT_T_D_W-1:0] x_r;      // block input, also residual-1 operand
    logic signed [`MAT_T_D_W-1:0] norm1_r;
    logic signed [HQ_W-1:0]       q_h_r, k_h_r;
    logic signed [HV_W-1:0]       v_h_r;
    logic signed [HS_W-1:0]       score_h_r;
    logic signed [HA_W-1:0]       centered_h_r;
    logic signed [HA_W-1:0]       exp_h_r;
    logic [HSUM_W-1:0]            sum_exp_h_r;
    logic signed [HA_W-1:0]       prob_h_r;
    logic signed [`MAT_T_D_W-1:0] ctx_r;    // context of all heads; pruned heads stay 0
    logic signed [`MAT_T_D_W-1:0] att_out_r;
    logic signed [`MAT_T_D_W-1:0] norm2_r;
    logic signed [`MAT_T_DFF_W-1:0] fc1_r;
    logic signed [`MAT_T_DFF_W-1:0] gelu_r;
    logic signed [`MAT_T_D_W-1:0] fc2_r;
    logic signed [`MAT_T_D_W-1:0] y_r;

    logic signed [`MAT_T_D_W-1:0] norm1_comb;
    logic signed [`T*`SCORE_WIDTH-1:0] score_row_comb;      // one query row of S_h
    logic signed [HA_W-1:0]       centered_h_comb;
    logic signed [HA_W-1:0]       exp_h_comb;
    logic [HSUM_W-1:0]            sum_exp_h_comb;
    logic signed [HA_W-1:0]       prob_h_comb;
    logic signed [`HEAD_DIM*`WIDTH-1:0] ctx_row_comb;       // one row of context_h
    logic signed [`MAT_T_D_W-1:0] att_out_comb;
    logic signed [`MAT_T_D_W-1:0] norm2_comb;
    logic signed [`MAT_T_DFF_W-1:0] gelu_comb;
    logic signed [`MAT_T_D_W-1:0] y_comb;

`ifdef MONARCH_ATTN
    // MonarchAttention registers of the current head. Rows are tokens t = k * MB + j.
    //   R side: one row of MB values (keys i of block k) per token (k, j).
    //   L side: one row of MM values (blocks k) per query token (l, j).
    logic signed [`T*MB*32-1:0]           rs_r;          // R scores, 32 bit
    logic signed [`T*MB*`WIDTH-1:0]       rc_r, re_r;    // centered, exp
    logic [`T*32-1:0]                     rsum_r;        // row sums of re_r
    logic signed [`T*MB*`WIDTH-1:0]       rp_r;          // R, Q0.12
    logic signed [`T*`HEAD_DIM*64-1:0]    al_r;          // mean keys, Q8.24
    logic signed [`T*32-1:0]              cl_r;          // sum p ln p, Q4.12
    logic signed [`T*`HEAD_DIM*`WIDTH-1:0] my_r;         // y = R V, Q4.12
    logic signed [`T*MM*64-1:0]           ls_r;          // L scores minus cl
    logic signed [`T*MM*`WIDTH-1:0]       lc_r, le_r;    // centered, exp
    logic [`T*32-1:0]                     lsum_r;        // row sums of le_r
    logic signed [`T*MM*`WIDTH-1:0]       lp_r;          // L, Q0.12

    logic signed [MM*MB*32-1:0]           rs_rows_comb;  // M1: rows (k, tok) of every block k
    logic signed [`T*MB*`WIDTH-1:0]       rc_comb, re_comb, rp_comb;
    logic [`T*32-1:0]                     rsum_comb;
    logic signed [MM*`HEAD_DIM*64-1:0]    al_rows_comb;  // M5: rows (k, tok)
    logic signed [MM*`HEAD_DIM*`WIDTH-1:0] my_rows_comb;
    logic signed [MM*32-1:0]              cl_rows_comb;
    logic signed [MB*MM*64-1:0]           ls_rows_comb;  // M6: rows (tok, j) of query block tok
    logic signed [`T*MM*`WIDTH-1:0]       lc_comb, le_comb, lp_comb;
    logic [`T*32-1:0]                     lsum_comb;
    logic signed [MB*`HEAD_DIM*`WIDTH-1:0] mctx_rows_comb; // M10: rows (tok, j)

`ifdef ATT_INT8
    // INT8 attention: 8-bit operands of the current head, and four groups (positions j or
    // query blocks l) per cycle in M1, M5, M6, M10.
    localparam int NG = 4;
    logic signed [`T*`HEAD_DIM*8-1:0]     q8_r, k8_r, v8_r;  // int8 Q, K, V
    logic signed [`T*`HEAD_DIM*8-1:0]     al8_r, y8_r;       // int8 mean keys, y
    logic signed [`HEAD_DIM*8-1:0]        q8_row [U], k8_row [U], v8_row [U];
    logic signed [NG*MM*MB*32-1:0]        rs8_rows_comb;     // M1, group g: rows (k, tok+g)
    logic signed [NG*MM*`HEAD_DIM*8-1:0]  al8_rows_comb, y8_rows_comb;   // M5
    logic signed [NG*MM*32-1:0]           cl8_rows_comb;
    logic signed [NG*MB*MM*64-1:0]        ls8_rows_comb;     // M6, group g: query block tok+g
    logic signed [NG*MB*`HEAD_DIM*`WIDTH-1:0] ctx8_rows_comb; // M10
    // Multipliers of the current head.
    logic [31:0] am_q, am_k, am_v, am_sqk, am_sv;
`endif
`endif

    // First of the 64 projection / context channels that belong to head h_cur.
    int base_d;
    assign base_d = (h_cur < `HEADS) ? int'(h_cur) * `HEAD_DIM : 0;

    assign first_head = next_kept_head(mask_r, 0);
    assign next_head  = next_kept_head(mask_r, int'(h_cur) + 1);

    assign in_ready     = (state == S_IDLE);
    assign out_valid    = (state == S_DONE);
    assign out_image_id = image_id_r;
    assign y_flat       = y_r;
    assign busy         = (state != S_IDLE);

    // ------------------------------------------------------------------ linear units
    // Unit u handles token row tok + u this cycle (row 0 when that is past the last token;
    // its result is then not stored).
    logic [6:0] lin_row [U];
    logic signed [`HEAD_DIM*64-1:0]     q_row_full [U];
    logic signed [`HEAD_DIM*64-1:0]     k_row_full [U];
    logic signed [`HEAD_DIM*`WIDTH-1:0] v_row      [U];
    logic signed [`DFF*`WIDTH-1:0]      fc1_row    [U];
    logic signed [`D*`WIDTH-1:0]        fc2_row    [U];

    generate
        for (genvar u = 0; u < U; u = u + 1) begin : g_lin
            assign lin_row[u] = (int'(tok) + u < `T) ? 7'(int'(tok) + u) : 7'd0;

            // H1: the 16 channels of head h_cur of Q, K and V for one token.
            linear_row_unit #(.IN_DIM(`D), .OUT_DIM(`HEAD_DIM), .W_ROWS(`D)) u_q (
                .x_row(norm1_r[int'(lin_row[u])*`D*`WIDTH +: `D*`WIDTH]), .row_base(16'(base_d)),
                .w_flat(wq_flat), .b_flat(bq_flat), .w8_flat(wq8_flat), .x_mult(xm_q), .y_mult_flat(ym_q_flat),
                .y_full_row(q_row_full[u]), .y_row());
            linear_row_unit #(.IN_DIM(`D), .OUT_DIM(`HEAD_DIM), .W_ROWS(`D)) u_k (
                .x_row(norm1_r[int'(lin_row[u])*`D*`WIDTH +: `D*`WIDTH]), .row_base(16'(base_d)),
                .w_flat(wk_flat), .b_flat(bk_flat), .w8_flat(wk8_flat), .x_mult(xm_k), .y_mult_flat(ym_k_flat),
                .y_full_row(k_row_full[u]), .y_row());
            linear_row_unit #(.IN_DIM(`D), .OUT_DIM(`HEAD_DIM), .W_ROWS(`D)) u_v (
                .x_row(norm1_r[int'(lin_row[u])*`D*`WIDTH +: `D*`WIDTH]), .row_base(16'(base_d)),
                .w_flat(wv_flat), .b_flat(bv_flat), .w8_flat(wv8_flat), .x_mult(xm_v), .y_mult_flat(ym_v_flat),
                .y_full_row(), .y_row(v_row[u]));

            // FC1 and FC2 for one token.
            linear_row_unit #(.IN_DIM(`D), .OUT_DIM(`DFF), .W_ROWS(`DFF)) u_fc1 (
                .x_row(norm2_r[int'(lin_row[u])*`D*`WIDTH +: `D*`WIDTH]), .row_base(16'd0),
                .w_flat(fc1_w_flat), .b_flat(fc1_b_flat), .w8_flat(fc1_w8_flat), .x_mult(xm_fc1), .y_mult_flat(ym_fc1_flat),
                .y_full_row(), .y_row(fc1_row[u]));
            linear_row_unit #(.IN_DIM(`DFF), .OUT_DIM(`D), .W_ROWS(`D)) u_fc2 (
                .x_row(gelu_r[int'(lin_row[u])*`DFF*`WIDTH +: `DFF*`WIDTH]), .row_base(16'd0),
                .w_flat(fc2_w_flat), .b_flat(fc2_b_flat), .w8_flat(fc2_w8_flat), .x_mult(xm_fc2), .y_mult_flat(ym_fc2_flat),
                .y_full_row(), .y_row(fc2_row[u]));
        end
    endgenerate

    // ------------------------------------------------------------------ attention units
`ifndef MONARCH_ATTN
    // H2: query row tok of S_h: S_h[tok][j] = sum of Q_h[tok][c] * K_h[j][c] over the 16
    //   channels c. Q8.24 * Q8.24 is Q16.48: >>> 36 gives Q4.12, >>> 2 divides by
    //   sqrt(HEAD_DIM) = 4. The result is saturated to 32 bit.
    always_comb begin
        logic signed [63:0] score_acc, qv, kv;
        score_row_comb = '0;
        for (int j = 0; j < `T; j = j + 1) begin
            score_acc = 64'sd0;
            for (int c = 0; c < `HEAD_DIM; c = c + 1) begin
                qv = `ELEM_W(q_h_r, int'(tok)*`HEAD_DIM+c, 64);
                kv = `ELEM_W(k_h_r, j*`HEAD_DIM+c, 64);
                score_acc = score_acc + qv * kv;
            end
            `ELEM_W(score_row_comb, j, `SCORE_WIDTH) = sat32((score_acc >>> 36) >>> 2);
        end
    end

    // H3: subtract the row maximum, so every value is <= 0 (numerically stable softmax).
    //   Values below -8.0 (-32768) are clamped; exp(-8) is about 1 LSB.
    always_comb begin
        integer i, j;
        logic signed [63:0] maxv, sv, diff;
        centered_h_comb = '0;
        for (i = 0; i < `T; i = i + 1) begin
            maxv = $signed(`ELEM_W(score_h_r, i*`T, `SCORE_WIDTH));
            for (j = 1; j < `T; j = j + 1) begin
                sv = $signed(`ELEM_W(score_h_r, i*`T+j, `SCORE_WIDTH));
                if (sv > maxv)
                    maxv = sv;
            end
            for (j = 0; j < `T; j = j + 1) begin
                sv = $signed(`ELEM_W(score_h_r, i*`T+j, `SCORE_WIDTH));
                diff = sv - maxv;
                if (diff < -64'sd32768)
                    diff = -64'sd32768;
                `ELEM(centered_h_comb, i*`T+j) = diff[`WIDTH-1:0];
            end
        end
    end

    // H4: exp by lookup table (Q4.12, at most 1.0 = 4096) and the sum of each row.
    always_comb begin
        integer i, j;
        logic signed [`WIDTH-1:0] exp_val;
        logic [31:0] sum_val;
        exp_h_comb = '0;
        sum_exp_h_comb = '0;
        for (i = 0; i < `T; i = i + 1) begin
            sum_val = 32'd0;
            for (j = 0; j < `T; j = j + 1) begin
                exp_val = exp_lut_lookup($signed(`ELEM(centered_h_r, i*`T+j)));
                `ELEM(exp_h_comb, i*`T+j) = exp_val;
                sum_val = sum_val + {16'd0, exp_val};
            end
            `ELEM_W(sum_exp_h_comb, i, 32) = sum_val;
        end
    end

    // H5: P_h = (exp << 12) / row_sum, Q4.12 in [0, 1]. The division truncates.
    always_comb begin
        integer i, j;
        logic [31:0] num, den;
        prob_h_comb = '0;
        for (i = 0; i < `T; i = i + 1) begin
            den = `ELEM_W(sum_exp_h_r, i, 32);
            for (j = 0; j < `T; j = j + 1) begin
                num = {16'd0, `ELEM(exp_h_r, i*`T+j)} << `FRAC;
                if (den == 32'd0)
                    `ELEM(prob_h_comb, i*`T+j) = {`WIDTH{1'b0}};
                else
                    `ELEM(prob_h_comb, i*`T+j) = num / den;
            end
        end
    end

    // H6: row tok of context_h = P_h * V_h, accumulated in Q8.24 and shifted back to Q4.12.
    always_comb begin
        logic signed [63:0] acc, pv, vv;
        ctx_row_comb = '0;
        for (int c = 0; c < `HEAD_DIM; c = c + 1) begin
            acc = 64'sd0;
            for (int t = 0; t < `T; t = t + 1) begin
                pv = $signed(`ELEM(prob_h_r, int'(tok)*`T+t));
                vv = $signed(`ELEM(v_h_r, t*`HEAD_DIM+c));
                acc = acc + pv * vv;
            end
            `ELEM(ctx_row_comb, c) = sat16(acc >>> `FRAC);
        end
    end
`else
    // ---------------------------------------------------------- MonarchAttention units
`ifndef ATT_INT8
    // Two shared multiplier arrays, the same size as the H2 and H6 units they replace. Every
    // multiplication of M1 .. M10 goes through them; a state selects the operands of all 800
    // lanes, and each step only adds up the products it needs (adders, no multipliers).
    //   array A: 800 lanes, 64-bit operands (like H2)   M1 R scores, M5 mean keys, M6 L scores
    //   array B: 800 lanes, 16-bit operands (like H6)   M5 y = R V, M10 context
    // Lane layout (p = lane index), with tok = j in M1/M5 and tok = l in M6/M10:
    //   M1  A  p = (k*MB + i)*16 + c    Q[k*MB+tok][c]  x K[k*MB+i][c]
    //   M5  A  p = (k*16 + d)*MB + i    R[k*MB+tok][i]  x K[k*MB+i][d]
    //   M5  B  p = (k*16 + d)*MB + i    R[k*MB+tok][i]  x V[k*MB+i][d]
    //   M6  A  p = (j*MM + k)*16 + c    Q[tok*MB+j][c]  x al[k*MB+j][c]
    //   M10 B  p = (j*16 + d)*MM + k    L[tok*MB+j][k]  x y[k*MB+j][d]
    // Products keep the low 64 bits, exactly as the 64-bit accumulators of H2 and H6 do.
    localparam int NLANES = `T * `HEAD_DIM;   // 800 = MM*MB*16 for every block size
    logic signed [63:0]       arr_a_x [NLANES], arr_a_y [NLANES], arr_a_p [NLANES];
    logic signed [`WIDTH-1:0] arr_b_x [NLANES], arr_b_y [NLANES];
    logic signed [31:0]       arr_b_p [NLANES];

    // Operand selection.
    always_comb begin
        for (int p = 0; p < NLANES; p = p + 1) begin
            arr_a_x[p] = 64'sd0; arr_a_y[p] = 64'sd0;
            arr_b_x[p] = '0;     arr_b_y[p] = '0;
        end
        case (state)
            S_M1_RSCORE:
                for (int k = 0; k < MM; k = k + 1)
                    for (int i = 0; i < MB; i = i + 1)
                        for (int c = 0; c < `HEAD_DIM; c = c + 1) begin
                            arr_a_x[(k*MB + i)*`HEAD_DIM + c] = `ELEM_W(q_h_r, (k*MB + int'(tok))*`HEAD_DIM + c, 64);
                            arr_a_y[(k*MB + i)*`HEAD_DIM + c] = `ELEM_W(k_h_r, (k*MB + i)*`HEAD_DIM + c, 64);
                        end
            S_M5_ALY:
                for (int k = 0; k < MM; k = k + 1)
                    for (int d = 0; d < `HEAD_DIM; d = d + 1)
                        for (int i = 0; i < MB; i = i + 1) begin
                            arr_a_x[(k*`HEAD_DIM + d)*MB + i] = 64'($signed(`ELEM(rp_r, (k*MB + int'(tok))*MB + i)));
                            arr_a_y[(k*`HEAD_DIM + d)*MB + i] = `ELEM_W(k_h_r, (k*MB + i)*`HEAD_DIM + d, 64);
                            arr_b_x[(k*`HEAD_DIM + d)*MB + i] = `ELEM(rp_r, (k*MB + int'(tok))*MB + i);
                            arr_b_y[(k*`HEAD_DIM + d)*MB + i] = `ELEM(v_h_r, (k*MB + i)*`HEAD_DIM + d);
                        end
            S_M6_LSCORE:
                for (int j = 0; j < MB; j = j + 1)
                    for (int k = 0; k < MM; k = k + 1)
                        for (int c = 0; c < `HEAD_DIM; c = c + 1) begin
                            arr_a_x[(j*MM + k)*`HEAD_DIM + c] = `ELEM_W(q_h_r, (int'(tok)*MB + j)*`HEAD_DIM + c, 64);
                            arr_a_y[(j*MM + k)*`HEAD_DIM + c] = `ELEM_W(al_r, (k*MB + j)*`HEAD_DIM + c, 64);
                        end
            S_M10_CTX:
                for (int j = 0; j < MB; j = j + 1)
                    for (int d = 0; d < `HEAD_DIM; d = d + 1)
                        for (int k = 0; k < MM; k = k + 1) begin
                            arr_b_x[(j*`HEAD_DIM + d)*MM + k] = `ELEM(lp_r, (int'(tok)*MB + j)*MM + k);
                            arr_b_y[(j*`HEAD_DIM + d)*MM + k] = `ELEM(my_r, (k*MB + j)*`HEAD_DIM + d);
                        end
            default: ;
        endcase
    end

    // The only multipliers of the MonarchAttention engine: 800 + 800 lanes.
    always_comb
        for (int p = 0; p < NLANES; p = p + 1) begin
            arr_a_p[p] = arr_a_x[p] * arr_a_y[p];
            arr_b_p[p] = arr_b_x[p] * arr_b_y[p];
        end

    // M1: rs[(k, tok)][i] = sat32((sum_c of lanes (k*MB+i)*16 + c >>> 36) >>> 2)
    always_comb begin
        logic signed [63:0] acc;
        rs_rows_comb = '0;
        for (int o = 0; o < MM*MB; o = o + 1) begin
            acc = 64'sd0;
            for (int c = 0; c < `HEAD_DIM; c = c + 1)
                acc = acc + arr_a_p[o*`HEAD_DIM + c];
            `ELEM_W(rs_rows_comb, o, 32) = sat32((acc >>> 36) >>> 2);
        end
    end
`endif

    // M2: subtract the row maximum (clamped at -8.0), as H3, over the MB keys of each row.
    always_comb begin
        logic signed [63:0] maxv, sv, diff;
        rc_comb = '0;
        for (int t = 0; t < `T; t = t + 1) begin
            maxv = $signed(`ELEM_W(rs_r, t*MB, 32));
            for (int i = 1; i < MB; i = i + 1) begin
                sv = $signed(`ELEM_W(rs_r, t*MB + i, 32));
                if (sv > maxv) maxv = sv;
            end
            for (int i = 0; i < MB; i = i + 1) begin
                diff = $signed(`ELEM_W(rs_r, t*MB + i, 32)) - maxv;
                if (diff < -64'sd32768) diff = -64'sd32768;
                `ELEM(rc_comb, t*MB + i) = diff[`WIDTH-1:0];
            end
        end
    end

    // M3: exp lookup and row sums, as H4.
    always_comb begin
        logic signed [`WIDTH-1:0] e;
        logic [31:0] s;
        re_comb = '0;
        rsum_comb = '0;
        for (int t = 0; t < `T; t = t + 1) begin
            s = 32'd0;
            for (int i = 0; i < MB; i = i + 1) begin
                e = exp_lut_lookup($signed(`ELEM(rc_r, t*MB + i)));
                `ELEM(re_comb, t*MB + i) = e;
                s = s + {16'd0, e};
            end
            `ELEM_W(rsum_comb, t, 32) = s;
        end
    end

    // M4: R = (exp << 12) / row sum, truncating, as H5.
    always_comb begin
        logic [31:0] num, den;
        rp_comb = '0;
        for (int t = 0; t < `T; t = t + 1) begin
            den = `ELEM_W(rsum_r, t, 32);
            for (int i = 0; i < MB; i = i + 1) begin
                num = {16'd0, `ELEM(re_r, t*MB + i)} << `FRAC;
                `ELEM(rp_comb, t*MB + i) = (den == 32'd0) ? {`WIDTH{1'b0}} : `WIDTH'(num / den);
            end
        end
    end

`ifndef ATT_INT8
    // M5: for position j = tok of every block k (row t = k*MB + j):
    //   al[t][d] = (sum_i of array A lanes (k*16+d)*MB + i) >>> 12         Q8.24
    //   y[t][d]  = sat16((sum_i of array B lanes (k*16+d)*MB + i) >>> 12)  Q4.12
    //   cl[t]    = sum_i xlogx(R[t][i])                         Q4.12  (50 table reads)
    always_comb begin
        logic signed [63:0] acc_k, acc_v;
        logic signed [31:0] csum;
        int t;
        al_rows_comb = '0;
        my_rows_comb = '0;
        cl_rows_comb = '0;
        for (int k = 0; k < MM; k = k + 1) begin
            t = k*MB + int'(tok);
            for (int d = 0; d < `HEAD_DIM; d = d + 1) begin
                acc_k = 64'sd0;
                acc_v = 64'sd0;
                for (int i = 0; i < MB; i = i + 1) begin
                    acc_k = acc_k + arr_a_p[(k*`HEAD_DIM + d)*MB + i];
                    acc_v = acc_v + 64'(arr_b_p[(k*`HEAD_DIM + d)*MB + i]);
                end
                `ELEM_W(al_rows_comb, k*`HEAD_DIM + d, 64) = acc_k >>> `FRAC;
                `ELEM(my_rows_comb, k*`HEAD_DIM + d) = sat16(acc_v >>> `FRAC);
            end
            csum = 32'sd0;
            for (int i = 0; i < MB; i = i + 1)
                csum = csum + 32'(xlogx_lut_lookup($signed(`ELEM(rp_r, t*MB + i))));
            `ELEM_W(cl_rows_comb, k, 32) = csum;
        end
    end

    // M6: L scores of the MB queries of block l = tok against every block k:
    //   ls[(l, j)][k] = sat32((sum_c of array A lanes (j*MM+k)*16 + c >>> 36) >>> 2) - cl[k*MB+j]
    always_comb begin
        logic signed [63:0] acc;
        ls_rows_comb = '0;
        for (int j = 0; j < MB; j = j + 1)
            for (int k = 0; k < MM; k = k + 1) begin
                acc = 64'sd0;
                for (int c = 0; c < `HEAD_DIM; c = c + 1)
                    acc = acc + arr_a_p[(j*MM + k)*`HEAD_DIM + c];
                `ELEM_W(ls_rows_comb, j*MM + k, 64) = 64'(sat32((acc >>> 36) >>> 2))
                                                      - 64'($signed(`ELEM_W(cl_r, k*MB + j, 32)));
            end
    end
`endif

    // M7: subtract the row maximum over the MM blocks (clamped at -8.0).
    always_comb begin
        logic signed [63:0] maxv, sv, diff;
        lc_comb = '0;
        for (int t = 0; t < `T; t = t + 1) begin
            maxv = $signed(`ELEM_W(ls_r, t*MM, 64));
            for (int k = 1; k < MM; k = k + 1) begin
                sv = $signed(`ELEM_W(ls_r, t*MM + k, 64));
                if (sv > maxv) maxv = sv;
            end
            for (int k = 0; k < MM; k = k + 1) begin
                diff = $signed(`ELEM_W(ls_r, t*MM + k, 64)) - maxv;
                if (diff < -64'sd32768) diff = -64'sd32768;
                `ELEM(lc_comb, t*MM + k) = diff[`WIDTH-1:0];
            end
        end
    end

    // M8: exp lookup and row sums.
    always_comb begin
        logic signed [`WIDTH-1:0] e;
        logic [31:0] s;
        le_comb = '0;
        lsum_comb = '0;
        for (int t = 0; t < `T; t = t + 1) begin
            s = 32'd0;
            for (int k = 0; k < MM; k = k + 1) begin
                e = exp_lut_lookup($signed(`ELEM(lc_r, t*MM + k)));
                `ELEM(le_comb, t*MM + k) = e;
                s = s + {16'd0, e};
            end
            `ELEM_W(lsum_comb, t, 32) = s;
        end
    end

    // M9: L = (exp << 12) / row sum, truncating.
    always_comb begin
        logic [31:0] num, den;
        lp_comb = '0;
        for (int t = 0; t < `T; t = t + 1) begin
            den = `ELEM_W(lsum_r, t, 32);
            for (int k = 0; k < MM; k = k + 1) begin
                num = {16'd0, `ELEM(le_r, t*MM + k)} << `FRAC;
                `ELEM(lp_comb, t*MM + k) = (den == 32'd0) ? {`WIDTH{1'b0}} : `WIDTH'(num / den);
            end
        end
    end

`ifndef ATT_INT8
    // M10: context of the MB queries of block l = tok:
    //   ctx[(l, j)][d] = sat16((sum_k of array B lanes (j*16+d)*MM + k) >>> 12)
    always_comb begin
        logic signed [63:0] acc;
        mctx_rows_comb = '0;
        for (int j = 0; j < MB; j = j + 1)
            for (int d = 0; d < `HEAD_DIM; d = d + 1) begin
                acc = 64'sd0;
                for (int k = 0; k < MM; k = k + 1)
                    acc = acc + 64'(arr_b_p[(j*`HEAD_DIM + d)*MM + k]);
                `ELEM(mctx_rows_comb, j*`HEAD_DIM + d) = sat16(acc >>> `FRAC);
            end
    end
`else
    // ------------------------------------------------- INT8 attention products (ATT_INT8)
    // Same steps, with 8-bit operands (vit_fixed.FixedPointViT.monarch_attention_int8). Under
    // the course rule an 8-bit multiplier is a quarter of a 16-bit one, so each 800-lane
    // 16-bit array becomes 4 x 800 = 3200 int8 lanes, and M1, M5, M6, M10 handle NG = 4
    // groups per cycle (positions j = tok + g in M1/M5, query blocks l = tok + g in M6/M10).
    //   array A: 3200 lanes   M1 q8 x k8, M5 r8 x k8, M6 q8 x al8
    //   array B: 3200 lanes   M5 r8 x v8, M10 l8 x y8
    // Lane p = g * 800 + (the 16-bit Monarch layout above). Probabilities r8, l8 are 0 .. 255
    // (unsigned 8 bit), the other operands int8 in [-127, 127].
    localparam int NLANES = `T * `HEAD_DIM;      // 800 lanes per group
    localparam int NL8 = NG * NLANES;            // 3200
    logic signed [8:0]  arr8_a_x [NL8], arr8_b_x [NL8];   // int8, or 0 .. 255
    logic signed [7:0]  arr8_a_y [NL8], arr8_b_y [NL8];   // int8
    logic signed [31:0] arr8_a_p [NL8], arr8_b_p [NL8];

    assign am_q   = (h_cur < `HEADS) ? att8_flat[(0*`HEADS + int'(h_cur))*32 +: 32] : 32'd0;
    assign am_k   = (h_cur < `HEADS) ? att8_flat[(1*`HEADS + int'(h_cur))*32 +: 32] : 32'd0;
    assign am_v   = (h_cur < `HEADS) ? att8_flat[(2*`HEADS + int'(h_cur))*32 +: 32] : 32'd0;
    assign am_sqk = (h_cur < `HEADS) ? att8_flat[(3*`HEADS + int'(h_cur))*32 +: 32] : 32'd0;
    assign am_sv  = (h_cur < `HEADS) ? att8_flat[(4*`HEADS + int'(h_cur))*32 +: 32] : 32'd0;

    // (acc * m + 2^23) >>> 24: an integer sum times a 32-bit multiplier, rounded.
    function automatic logic signed [63:0] rescale24(input logic signed [63:0] acc, input logic [31:0] m);
        rescale24 = (acc * $signed({32'd0, m}) + 64'sd8388608) >>> 24;
    endfunction
    // rescale24 clipped to int8 [-127, 127].
    function automatic logic signed [7:0] to_int8(input logic signed [63:0] acc, input logic [31:0] m);
        logic signed [63:0] t;
        t = rescale24(acc, m);
        if (t > 64'sd127) t = 64'sd127;
        if (t < -64'sd127) t = -64'sd127;
        to_int8 = t[7:0];
    endfunction
    // Q0.12 probability (0 .. 4096) -> 0 .. 255: (p * 255 + 2048) >> 12.
    function automatic logic signed [8:0] prob8(input logic signed [`WIDTH-1:0] p);
        logic [31:0] t;
        t = ({16'd0, p} * 32'd255 + 32'd2048) >> 12;
        prob8 = t[8:0];
    endfunction

    // H1: Q, K, V of each linear unit's token row to int8 with the head's multipliers. In
    // the INT8 build Q and K arrive as Q4.12 << 12, so >>> 12 gives the Q4.12 value back.
    generate
        for (genvar u = 0; u < U; u = u + 1) begin : g_to8
            always_comb
                for (int c = 0; c < `HEAD_DIM; c = c + 1) begin
                    // $signed: a part-select is unsigned, and >>> must be arithmetic here.
                    q8_row[u][c*8 +: 8] = to_int8($signed(`ELEM_W(q_row_full[u], c, 64)) >>> `FRAC, am_q);
                    k8_row[u][c*8 +: 8] = to_int8($signed(`ELEM_W(k_row_full[u], c, 64)) >>> `FRAC, am_k);
                    v8_row[u][c*8 +: 8] = to_int8(64'($signed(`ELEM(v_row[u], c))), am_v);
                end
        end
    endgenerate

    // Operand selection for the two int8 arrays; group g handles position / block tok + g
    // (lanes of a group past the last position or block stay zero).
    always_comb begin
        int j, l;
        for (int p = 0; p < NL8; p = p + 1) begin
            arr8_a_x[p] = '0; arr8_a_y[p] = '0;
            arr8_b_x[p] = '0; arr8_b_y[p] = '0;
        end
        for (int g = 0; g < NG; g = g + 1) begin
            j = int'(tok) + g;     // M1, M5
            l = int'(tok) + g;     // M6, M10
            case (state)
                S_M1_RSCORE: if (j < MB)
                    for (int k = 0; k < MM; k = k + 1)
                        for (int i = 0; i < MB; i = i + 1)
                            for (int c = 0; c < `HEAD_DIM; c = c + 1) begin
                                arr8_a_x[g*NLANES + (k*MB + i)*`HEAD_DIM + c] = 9'($signed(q8_r[((k*MB + j)*`HEAD_DIM + c)*8 +: 8]));
                                arr8_a_y[g*NLANES + (k*MB + i)*`HEAD_DIM + c] = k8_r[((k*MB + i)*`HEAD_DIM + c)*8 +: 8];
                            end
                S_M5_ALY: if (j < MB)
                    for (int k = 0; k < MM; k = k + 1)
                        for (int d = 0; d < `HEAD_DIM; d = d + 1)
                            for (int i = 0; i < MB; i = i + 1) begin
                                arr8_a_x[g*NLANES + (k*`HEAD_DIM + d)*MB + i] = prob8(`ELEM(rp_r, (k*MB + j)*MB + i));
                                arr8_a_y[g*NLANES + (k*`HEAD_DIM + d)*MB + i] = k8_r[((k*MB + i)*`HEAD_DIM + d)*8 +: 8];
                                arr8_b_x[g*NLANES + (k*`HEAD_DIM + d)*MB + i] = prob8(`ELEM(rp_r, (k*MB + j)*MB + i));
                                arr8_b_y[g*NLANES + (k*`HEAD_DIM + d)*MB + i] = v8_r[((k*MB + i)*`HEAD_DIM + d)*8 +: 8];
                            end
                S_M6_LSCORE: if (l < MM)
                    for (int jj = 0; jj < MB; jj = jj + 1)
                        for (int k = 0; k < MM; k = k + 1)
                            for (int c = 0; c < `HEAD_DIM; c = c + 1) begin
                                arr8_a_x[g*NLANES + (jj*MM + k)*`HEAD_DIM + c] = 9'($signed(q8_r[((l*MB + jj)*`HEAD_DIM + c)*8 +: 8]));
                                arr8_a_y[g*NLANES + (jj*MM + k)*`HEAD_DIM + c] = al8_r[((k*MB + jj)*`HEAD_DIM + c)*8 +: 8];
                            end
                S_M10_CTX: if (l < MM)
                    for (int jj = 0; jj < MB; jj = jj + 1)
                        for (int d = 0; d < `HEAD_DIM; d = d + 1)
                            for (int k = 0; k < MM; k = k + 1) begin
                                arr8_b_x[g*NLANES + (jj*`HEAD_DIM + d)*MM + k] = prob8(`ELEM(lp_r, (l*MB + jj)*MM + k));
                                arr8_b_y[g*NLANES + (jj*`HEAD_DIM + d)*MM + k] = y8_r[((k*MB + jj)*`HEAD_DIM + d)*8 +: 8];
                            end
                default: ;
            endcase
        end
    end

    // The only attention multipliers: 3200 + 3200 int8 lanes.
    always_comb
        for (int p = 0; p < NL8; p = p + 1) begin
            arr8_a_p[p] = 32'(arr8_a_x[p]) * 32'(arr8_a_y[p]);
            arr8_b_p[p] = 32'(arr8_b_x[p]) * 32'(arr8_b_y[p]);
        end

    // M1: rs[(k, tok+g)][i] = rescale24(sum_c of group g lanes (k*MB+i)*16 + c, sqk)
    always_comb begin
        logic signed [63:0] acc;
        rs8_rows_comb = '0;
        for (int g = 0; g < NG; g = g + 1)
            for (int o = 0; o < MM*MB; o = o + 1) begin
                acc = 64'sd0;
                for (int c = 0; c < `HEAD_DIM; c = c + 1)
                    acc = acc + 64'(arr8_a_p[g*NLANES + o*`HEAD_DIM + c]);
                `ELEM_W(rs8_rows_comb, g*MM*MB + o, 32) = 32'(rescale24(acc, am_sqk));
            end
    end

    // M5: rows t = k*MB + tok + g:
    //   al8[t][d] = to_int8(sum_i r8 * k8, 65793),  y8[t][d] = to_int8(sum_i r8 * v8, 65793)
    //   (65793 = 2^24 / 255 = 2^16 + 2^8 + 1, a sum of shifts)
    //   cl[t] = sum_i xlogx(R[t][i]) from the 12-bit probabilities
    always_comb begin
        logic signed [63:0] acc_k, acc_v;
        logic signed [31:0] csum;
        int t;
        al8_rows_comb = '0;
        y8_rows_comb = '0;
        cl8_rows_comb = '0;
        for (int g = 0; g < NG; g = g + 1)
            for (int k = 0; k < MM; k = k + 1) begin
                t = k*MB + int'(tok) + g;
                for (int d = 0; d < `HEAD_DIM; d = d + 1) begin
                    acc_k = 64'sd0;
                    acc_v = 64'sd0;
                    for (int i = 0; i < MB; i = i + 1) begin
                        acc_k = acc_k + 64'(arr8_a_p[g*NLANES + (k*`HEAD_DIM + d)*MB + i]);
                        acc_v = acc_v + 64'(arr8_b_p[g*NLANES + (k*`HEAD_DIM + d)*MB + i]);
                    end
                    al8_rows_comb[((g*MM + k)*`HEAD_DIM + d)*8 +: 8] = to_int8(acc_k, 32'd65793);
                    y8_rows_comb[((g*MM + k)*`HEAD_DIM + d)*8 +: 8] = to_int8(acc_v, 32'd65793);
                end
                csum = 32'sd0;
                if (int'(tok) + g < MB)
                    for (int i = 0; i < MB; i = i + 1)
                        csum = csum + 32'(xlogx_lut_lookup($signed(`ELEM(rp_r, t*MB + i))));
                `ELEM_W(cl8_rows_comb, g*MM + k, 32) = csum;
            end
    end

    // M6: ls[(tok+g, j)][k] = rescale24(sum_c of group g lanes (j*MM+k)*16 + c, sqk) - cl[k*MB+j]
    always_comb begin
        logic signed [63:0] acc;
        ls8_rows_comb = '0;
        for (int g = 0; g < NG; g = g + 1)
            for (int j = 0; j < MB; j = j + 1)
                for (int k = 0; k < MM; k = k + 1) begin
                    acc = 64'sd0;
                    for (int c = 0; c < `HEAD_DIM; c = c + 1)
                        acc = acc + 64'(arr8_a_p[g*NLANES + (j*MM + k)*`HEAD_DIM + c]);
                    `ELEM_W(ls8_rows_comb, (g*MB + j)*MM + k, 64) = rescale24(acc, am_sqk)
                                                                - 64'($signed(`ELEM_W(cl_r, k*MB + j, 32)));
                end
    end

    // M10: ctx[(tok+g, j)][d] = sat16(rescale24(sum_k of group g lanes (j*16+d)*MM + k, sv))
    always_comb begin
        logic signed [63:0] acc;
        ctx8_rows_comb = '0;
        for (int g = 0; g < NG; g = g + 1)
            for (int j = 0; j < MB; j = j + 1)
                for (int d = 0; d < `HEAD_DIM; d = d + 1) begin
                    acc = 64'sd0;
                    for (int k = 0; k < MM; k = k + 1)
                        acc = acc + 64'(arr8_b_p[g*NLANES + (j*`HEAD_DIM + d)*MM + k]);
                    `ELEM(ctx8_rows_comb, (g*MB + j)*`HEAD_DIM + d) = sat16(rescale24(acc, am_sv));
                end
    end
`endif
`endif

    // ------------------------------------------------------------------ element-wise steps
    norm_stage_50x64 u_norm1 (.x_flat(x_r), .w_flat(n1w_flat), .b_flat(n1b_flat), .y_flat(norm1_comb));
    residual_add_50x64 u_residual1 (.a_flat(x_r), .b_flat(ctx_r), .y_flat(att_out_comb));
    norm_stage_50x64 u_norm2 (.x_flat(att_out_r), .w_flat(n2w_flat), .b_flat(n2b_flat), .y_flat(norm2_comb));
    gelu_stage_50x128 u_gelu (.x_flat(fc1_r), .y_flat(gelu_comb));
    residual_add_50x64 u_residual2 (.a_flat(att_out_r), .b_flat(fc2_r), .y_flat(y_comb));

    // ------------------------------------------------------------------ state machine
    // Each state stores the result of its micro-step. Token-serial states advance tok and
    // move on after the last token row.
    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            state <= S_IDLE;
            tok <= '0;
            h_cur <= '0;
            mask_r <= '0;
            image_id_r <= 16'd0;
            x_r <= '0;
            norm1_r <= '0;
            q_h_r <= '0; k_h_r <= '0; v_h_r <= '0;
            score_h_r <= '0; centered_h_r <= '0;
            exp_h_r <= '0; sum_exp_h_r <= '0; prob_h_r <= '0;
`ifdef MONARCH_ATTN
            rs_r <= '0; rc_r <= '0; re_r <= '0; rsum_r <= '0; rp_r <= '0;
            al_r <= '0; cl_r <= '0; my_r <= '0;
            ls_r <= '0; lc_r <= '0; le_r <= '0; lsum_r <= '0; lp_r <= '0;
`ifdef ATT_INT8
            q8_r <= '0; k8_r <= '0; v8_r <= '0; al8_r <= '0; y8_r <= '0;
`endif
`endif
            ctx_r <= '0;
            att_out_r <= '0;
            norm2_r <= '0;
            fc1_r <= '0;
            gelu_r <= '0;
            fc2_r <= '0;
            y_r <= '0;
        end else begin
            case (state)
                S_IDLE: begin
                    if (in_valid) begin
                        x_r <= x_flat;
                        image_id_r <= in_image_id;
                        mask_r <= head_mask;
                        ctx_r <= '0;
                        tok <= '0;
                        state <= S_LN1;
                    end
                end
                S_LN1: begin
                    norm1_r <= norm1_comb;
                    // First kept head, or straight to residual 1 if every head of this
                    // block is pruned.
                    h_cur <= first_head;
                    state <= (first_head < `HEADS) ? S_H1_QKV : S_RES1;
                end
                S_H1_QKV: begin
                    for (int u = 0; u < U; u = u + 1)
                        if (int'(tok) + u < `T) begin
                            q_h_r[(int'(tok)+u)*`HEAD_DIM*64 +: `HEAD_DIM*64] <= q_row_full[u];
                            k_h_r[(int'(tok)+u)*`HEAD_DIM*64 +: `HEAD_DIM*64] <= k_row_full[u];
                            v_h_r[(int'(tok)+u)*`HEAD_DIM*`WIDTH +: `HEAD_DIM*`WIDTH] <= v_row[u];
`ifdef ATT_INT8
                            q8_r[(int'(tok)+u)*`HEAD_DIM*8 +: `HEAD_DIM*8] <= q8_row[u];
                            k8_r[(int'(tok)+u)*`HEAD_DIM*8 +: `HEAD_DIM*8] <= k8_row[u];
                            v8_r[(int'(tok)+u)*`HEAD_DIM*8 +: `HEAD_DIM*8] <= v8_row[u];
`endif
                        end
                    if (int'(tok) + U >= `T) begin
                        tok <= '0;
                        state <= S_ATT_FIRST;
                    end else begin
                        tok <= tok + 7'(U);
                    end
                end
`ifndef MONARCH_ATTN
                S_H2_SCORE: begin
                    score_h_r[int'(tok)*`T*`SCORE_WIDTH +: `T*`SCORE_WIDTH] <= score_row_comb;
                    if (int'(tok) == `T - 1) begin
                        tok <= '0;
                        state <= S_H3_CENTER;
                    end else begin
                        tok <= tok + 7'd1;
                    end
                end
                S_H3_CENTER: begin
                    centered_h_r <= centered_h_comb;
                    state <= S_H4_EXP;
                end
                S_H4_EXP: begin
                    exp_h_r <= exp_h_comb;
                    sum_exp_h_r <= sum_exp_h_comb;
                    state <= S_H5_PROB;
                end
                S_H5_PROB: begin
                    prob_h_r <= prob_h_comb;
                    state <= S_H6_PV;
                end
                S_H6_PV: begin
                    ctx_r[(int'(tok)*`D + base_d)*`WIDTH +: `HEAD_DIM*`WIDTH] <= ctx_row_comb;
                    if (int'(tok) == `T - 1) begin
                        tok <= '0;
                        // Next kept head, or on to residual 1 after the last one.
                        h_cur <= next_head;
                        state <= (next_head < `HEADS) ? S_H1_QKV : S_RES1;
                    end else begin
                        tok <= tok + 7'd1;
                    end
                end
`else
`ifndef ATT_INT8
                // tok = position j inside every block.
                S_M1_RSCORE: begin
                    for (int k = 0; k < MM; k = k + 1)
                        rs_r[(k*MB + int'(tok))*MB*32 +: MB*32] <= rs_rows_comb[k*MB*32 +: MB*32];
                    if (int'(tok) == MB - 1) begin
                        tok <= '0;
                        state <= S_M2_RCENTER;
                    end else begin
                        tok <= tok + 7'd1;
                    end
                end
`else
                // tok = first of the NG positions j handled this cycle.
                S_M1_RSCORE: begin
                    for (int g = 0; g < NG; g = g + 1)
                        if (int'(tok) + g < MB)
                            for (int k = 0; k < MM; k = k + 1)
                                rs_r[(k*MB + int'(tok) + g)*MB*32 +: MB*32] <= rs8_rows_comb[(g*MM + k)*MB*32 +: MB*32];
                    if (int'(tok) + NG >= MB) begin
                        tok <= '0;
                        state <= S_M2_RCENTER;
                    end else begin
                        tok <= tok + 7'(NG);
                    end
                end
`endif
                S_M2_RCENTER: begin
                    rc_r <= rc_comb;
                    state <= S_M3_REXP;
                end
                S_M3_REXP: begin
                    re_r <= re_comb;
                    rsum_r <= rsum_comb;
                    state <= S_M4_RPROB;
                end
                S_M4_RPROB: begin
                    rp_r <= rp_comb;
                    state <= S_M5_ALY;
                end
`ifndef ATT_INT8
                // tok = position j inside every block.
                S_M5_ALY: begin
                    for (int k = 0; k < MM; k = k + 1) begin
                        al_r[(k*MB + int'(tok))*`HEAD_DIM*64 +: `HEAD_DIM*64] <= al_rows_comb[k*`HEAD_DIM*64 +: `HEAD_DIM*64];
                        my_r[(k*MB + int'(tok))*`HEAD_DIM*`WIDTH +: `HEAD_DIM*`WIDTH] <= my_rows_comb[k*`HEAD_DIM*`WIDTH +: `HEAD_DIM*`WIDTH];
                        cl_r[(k*MB + int'(tok))*32 +: 32] <= cl_rows_comb[k*32 +: 32];
                    end
                    if (int'(tok) == MB - 1) begin
                        tok <= '0;
                        state <= S_M6_LSCORE;
                    end else begin
                        tok <= tok + 7'd1;
                    end
                end
                // tok = query block l; its MB rows are contiguous.
                S_M6_LSCORE: begin
                    ls_r[int'(tok)*MB*MM*64 +: MB*MM*64] <= ls_rows_comb;
                    if (int'(tok) == MM - 1) begin
                        tok <= '0;
                        state <= S_M7_LCENTER;
                    end else begin
                        tok <= tok + 7'd1;
                    end
                end
`else
                // tok = first of the NG positions j handled this cycle.
                S_M5_ALY: begin
                    for (int g = 0; g < NG; g = g + 1)
                        if (int'(tok) + g < MB)
                            for (int k = 0; k < MM; k = k + 1) begin
                                al8_r[(k*MB + int'(tok) + g)*`HEAD_DIM*8 +: `HEAD_DIM*8] <= al8_rows_comb[(g*MM + k)*`HEAD_DIM*8 +: `HEAD_DIM*8];
                                y8_r[(k*MB + int'(tok) + g)*`HEAD_DIM*8 +: `HEAD_DIM*8] <= y8_rows_comb[(g*MM + k)*`HEAD_DIM*8 +: `HEAD_DIM*8];
                                cl_r[(k*MB + int'(tok) + g)*32 +: 32] <= cl8_rows_comb[(g*MM + k)*32 +: 32];
                            end
                    if (int'(tok) + NG >= MB) begin
                        tok <= '0;
                        state <= S_M6_LSCORE;
                    end else begin
                        tok <= tok + 7'(NG);
                    end
                end
                // tok = first of the NG query blocks l handled this cycle.
                S_M6_LSCORE: begin
                    for (int g = 0; g < NG; g = g + 1)
                        if (int'(tok) + g < MM)
                            ls_r[(int'(tok) + g)*MB*MM*64 +: MB*MM*64] <= ls8_rows_comb[g*MB*MM*64 +: MB*MM*64];
                    if (int'(tok) + NG >= MM) begin
                        tok <= '0;
                        state <= S_M7_LCENTER;
                    end else begin
                        tok <= tok + 7'(NG);
                    end
                end
`endif
                S_M7_LCENTER: begin
                    lc_r <= lc_comb;
                    state <= S_M8_LEXP;
                end
                S_M8_LEXP: begin
                    le_r <= le_comb;
                    lsum_r <= lsum_comb;
                    state <= S_M9_LPROB;
                end
                S_M9_LPROB: begin
                    lp_r <= lp_comb;
                    state <= S_M10_CTX;
                end
`ifndef ATT_INT8
                // tok = query block l: context rows l*MB .. l*MB + MB - 1 of head h_cur.
                S_M10_CTX: begin
                    for (int j = 0; j < MB; j = j + 1)
                        ctx_r[((int'(tok)*MB + j)*`D + base_d)*`WIDTH +: `HEAD_DIM*`WIDTH]
                            <= mctx_rows_comb[j*`HEAD_DIM*`WIDTH +: `HEAD_DIM*`WIDTH];
                    if (int'(tok) == MM - 1) begin
                        tok <= '0;
                        h_cur <= next_head;
                        state <= (next_head < `HEADS) ? S_H1_QKV : S_RES1;
                    end else begin
                        tok <= tok + 7'd1;
                    end
                end
`else
                // tok = first of the NG query blocks l handled this cycle.
                S_M10_CTX: begin
                    for (int g = 0; g < NG; g = g + 1)
                        if (int'(tok) + g < MM)
                            for (int j = 0; j < MB; j = j + 1)
                                ctx_r[(((int'(tok) + g)*MB + j)*`D + base_d)*`WIDTH +: `HEAD_DIM*`WIDTH]
                                    <= ctx8_rows_comb[(g*MB + j)*`HEAD_DIM*`WIDTH +: `HEAD_DIM*`WIDTH];
                    if (int'(tok) + NG >= MM) begin
                        tok <= '0;
                        h_cur <= next_head;
                        state <= (next_head < `HEADS) ? S_H1_QKV : S_RES1;
                    end else begin
                        tok <= tok + 7'(NG);
                    end
                end
`endif
`endif
                S_RES1: begin
                    att_out_r <= att_out_comb;
                    state <= S_LN2;
                end
                S_LN2: begin
                    norm2_r <= norm2_comb;
                    state <= S_FC1;
                end
                S_FC1: begin
                    for (int u = 0; u < U; u = u + 1)
                        if (int'(tok) + u < `T)
                            fc1_r[(int'(tok)+u)*`DFF*`WIDTH +: `DFF*`WIDTH] <= fc1_row[u];
                    if (int'(tok) + U >= `T) begin
                        tok <= '0;
                        state <= S_GELU;
                    end else begin
                        tok <= tok + 7'(U);
                    end
                end
                S_GELU: begin
                    gelu_r <= gelu_comb;
                    state <= S_FC2;
                end
                S_FC2: begin
                    for (int u = 0; u < U; u = u + 1)
                        if (int'(tok) + u < `T)
                            fc2_r[(int'(tok)+u)*`D*`WIDTH +: `D*`WIDTH] <= fc2_row[u];
                    if (int'(tok) + U >= `T) begin
                        tok <= '0;
                        state <= S_RES2;
                    end else begin
                        tok <= tok + 7'(U);
                    end
                end
                S_RES2: begin
                    y_r <= y_comb;
                    state <= S_DONE;
                end
                S_DONE: begin
                    if (out_ready)
                        state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
