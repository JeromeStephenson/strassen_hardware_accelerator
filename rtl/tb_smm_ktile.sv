`timescale 1ns/1ps
module tb_smm_ktile;
  localparam int R=2,BN=8,DW=16,N=32,TG=4,OUT_W=52,IW=7;
  localparam int ELEMS=128, IN_BITS=ELEMS*DW, OT_BITS=ELEMS*OUT_W;
  localparam int ROWS=8, NT=6, CLKP=10; // NT must be even for pairs

  logic clk=0; always #(CLKP/2) clk=~clk;
  logic rst_n;
  logic [IW-1:0] a_info,b_info,c_info;
  logic signed [IN_BITS-1:0] a_row,b_row;
  logic signed [OT_BITS-1:0] c_row;
  logic c_valid,a_ready,b_ready,busy,done;

  smm_mxu_flags #(.TOP_N(N),.SMM_R(R),.BLOCK_N(BN),.TOP_G(TG),.DATA_W(DW)) dut (
    .clk(clk),.rst_n(rst_n),
    .a_info(a_info),.a_row(a_row),.b_info(b_info),.b_row(b_row),
    .c_info(c_info),.c_row(c_row),.c_valid(c_valid),
    .a_ready(a_ready),.b_ready(b_ready),.busy(busy),.done(done));

  int A[NT][N][N],B[NT][N][N];
  longint Cg[NT/2][N][N],Cd[N][N]; // Cg sized for pairs
  logic [IW-1:0] a_hist[NT*ROWS];
  int cyc=0,errors=0,tiles_ok=0;
  int a_seen=0,b_seen=0,c_seen=0,c_done=0;
  int mr,mc,bad;
  logic signed [OUT_W-1:0] csmp;

  function automatic void idx2rc(input int e,input int i,output int r,output int c);
    int rem=e,rr=0,cc=0;
    for(int l=0;l<R;l++) begin
      int ch=(1<<(2*(R-1-l)))*BN, bl=BN<<(R-1-l), q=rem/ch;
      rem%=ch; rr+=(q>>1)*bl; cc+=(q&1)*bl;
    end
    r=rr+i; c=cc+rem;
  endfunction

  function automatic logic [IN_BITS-1:0] pack(input int t,input bit isb,input int i);
    logic [IN_BITS-1:0] v='0; int r,c;
    for(int e=0;e<ELEMS;e++) begin
      idx2rc(e,i,r,c);
      v[e*DW+:DW]=DW'(isb?B[t][r][c]:A[t][r][c]);
    end
    return v;
  endfunction

  // FIX APPLIED HERE: first/last tile_k are TILE-LEVEL flags (high for all 8 rows of the tile)
  always @(negedge clk) begin
    if (rst_n && b_seen<NT*ROWS) begin
      b_info='0;
      b_info[0]=1'b1;
      b_info[1]=(b_seen%ROWS==0);                 // new_tile_k: pulse on first row of every tile
      b_info[2]=( (b_seen%(2*ROWS)) < ROWS );     // first_tile_k: high for ALL rows of 1st tile in pair
      b_info[3]=( (b_seen%(2*ROWS)) >= ROWS );    // last_tile_k: high for ALL rows of 2nd tile in pair
      b_row=pack(b_seen/ROWS,1,b_seen%ROWS);
    end else begin
      b_info='0; b_row='0;
    end
  end

  // FIX APPLIED HERE: same for A-side
  always @(negedge clk) begin
    if (rst_n && a_seen<NT*ROWS) begin
      a_info='0;
      a_info[0]=1'b1;
      a_info[1]=(a_seen%ROWS==0);
      a_info[2]=( (a_seen%(2*ROWS)) < ROWS );
      a_info[3]=( (a_seen%(2*ROWS)) >= ROWS );
      a_row=pack(a_seen/ROWS,0,a_seen%ROWS);
    end else begin
      a_info='0; a_row='0;
    end
  end

  always @(posedge clk) begin
    cyc++;
    if (rst_n) begin
      if (b_info[0] && b_ready) b_seen++;
      if (a_info[0] && a_ready) begin
        a_hist[a_seen]=a_info;
        a_seen++;
      end
      if (c_valid) begin
        if (c_info !== a_hist[c_seen]) begin
          errors++;
          $display("FLAG ERR row %0d: c_info=%b expected=%b",c_seen,c_info,a_hist[c_seen]);
        end
        for(int e=0;e<ELEMS;e++) begin
          idx2rc(e,c_seen%ROWS,mr,mc);
          csmp=c_row[e*OUT_W+:OUT_W];
          // Mock accum_mem: reset on first_tile_k, else accumulate
          if (c_info[2]) // first_tile_k
            Cd[mr][mc] = longint'(csmp);
          else
            Cd[mr][mc] = Cd[mr][mc] + longint'(csmp);
        end
        c_seen++;
        if (c_seen%ROWS==0) c_done++;
      end
    end
  end

  initial begin
    for(int t=0;t<NT;t++) for(int i=0;i<N;i++) for(int j=0;j<N;j++) begin
      A[t][i][j]=$urandom_range(0,65535)-32768;
      B[t][i][j]=$urandom_range(0,65535)-32768;
    end
    // Golden model: sum 2 tiles per pair (K=64)
    for(int p=0;p<NT/2;p++)
      for(int i=0;i<N;i++)
        for(int j=0;j<N;j++) begin
          Cg[p][i][j]=0;
          for(int t=2*p;t<2*p+2;t++)
            for(int k=0;k<N;k++)
              Cg[p][i][j]+=longint'(A[t][i][k])*longint'(B[t][k][j]);
        end

    rst_n=0; a_info='0; b_info='0; a_row='0; b_row='0;
    repeat(4) @(negedge clk); rst_n=1;
    $display("=== K-tile accum: %0d pairs (K=64), check accum + flags ===",NT/2);
    for(int p=0;p<NT/2;p++) begin
      wait(c_done>=(p+1)*2);
      bad=0;
      for(int i=0;i<N;i++) for(int j=0;j<N;j++)
        if(Cd[i][j]!==Cg[p][i][j]) begin
          if(bad<4) $display("  mismatch pair %0d [%0d][%0d] got %0d exp %0d",p,i,j,Cd[i][j],Cg[p][i][j]);
          bad++;
        end
      if(bad==0) begin tiles_ok++; $display("PASS pair %0d (accum+flags)",p); end
      else begin errors++; $display("FAIL pair %0d (%0d data errors)",p,bad); end
    end
    $display("=== %0d/%0d pairs ok, %0d total errors : %s ===",
             tiles_ok,NT/2,errors,(errors==0)?"ALL PASS":"FAILURES");
    $finish;
  end
  initial begin #(CLKP*200000); $display("TIMEOUT"); $finish; end
endmodule


