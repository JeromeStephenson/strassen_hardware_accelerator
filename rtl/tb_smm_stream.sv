`timescale 1ns/1ps
module tb_smm_stream;
  localparam int R=2,BN=8,DW=16,ACC_W=48,N=32,TG=4,OUT_W=52;
  localparam int ELEMS=128, IN_BITS=ELEMS*DW, OT_BITS=ELEMS*OUT_W;
  localparam int ROWS=8, NMULT=3136, LAT_EXP=15, CLKP=10, NT=8;

  logic clk=0; always #(CLKP/2) clk=~clk;
  logic rst_n,start,busy,done;
  logic [1:0] active_bank;
  logic b_ready,b_valid,a_ready,a_valid,c_valid;
  logic [IN_BITS-1:0] b_row,a_row;
  logic [OT_BITS-1:0] c_row;

  smm2_top_dbuf #(.TOP_N(N),.SMM_R(R),.BLOCK_N(BN),.TOP_G(TG),.DATA_W(DW),.ACC_W(ACC_W)) dut (
    .clk(clk),.rst_n(rst_n),.start(start),.busy(busy),.done(done),
    .active_bank(active_bank),
    .b_ready(b_ready),.b_valid(b_valid),.b_row(b_row),
    .a_ready(a_ready),.a_valid(a_valid),.a_row(a_row),
    .c_valid(c_valid),.c_row(c_row));

  int A[NT][N][N], B[NT][N][N];
  longint Cg[NT][N][N], Cd[N][N];
  int cyc=0, errors=0, tiles_ok=0;
  int a_seen=0, b_seen=0, c_seen=0, c_done=0;
  int fa_arr[NT], fc_arr[NT];
  int mr,mc; logic signed [OUT_W-1:0] csmp;
  int bad,lat,per;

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

  // acceptance counters + C capture (posedge, blocking -> deterministic)
  always @(posedge clk) begin
    cyc++;
    if (rst_n) begin
      if (b_valid && b_ready) b_seen++;
      if (a_valid && a_ready) begin
        if (a_seen%ROWS==0) fa_arr[a_seen/ROWS]=cyc;
        a_seen++;
      end
      if (c_valid) begin
        for(int e=0;e<ELEMS;e++) begin
          idx2rc(e,c_seen%ROWS,mr,mc);
          csmp=c_row[e*OUT_W+:OUT_W];
          Cd[mr][mc]=longint'(csmp);
        end
        if(c_seen%ROWS==0) fc_arr[c_seen/ROWS]=cyc;
        c_seen++;
        if(c_seen%ROWS==0) c_done++;
      end
    end
  end

  // free-running presenters: row = seen%ROWS of tile seen/ROWS, paced by ready
  always @(negedge clk) begin
    if (rst_n && b_seen < NT*ROWS) begin
      b_valid=1; b_row=pack(b_seen/ROWS,1,b_seen%ROWS);
    end else b_valid=0;
  end
  always @(negedge clk) begin
    if (rst_n && a_seen < NT*ROWS) begin
      a_valid=1; a_row=pack(a_seen/ROWS,0,a_seen%ROWS);
    end else a_valid=0;
  end

  initial begin
    for(int t=0;t<NT;t++) for(int i=0;i<N;i++) for(int j=0;j<N;j++) begin
      A[t][i][j]=$urandom_range(0,65535)-32768;
      B[t][i][j]=$urandom_range(0,65535)-32768;
      Cg[t][i][j]=0;
    end
    for(int t=0;t<NT;t++) for(int i=0;i<N;i++) for(int j=0;j<N;j++)
      for(int k=0;k<N;k++) Cg[t][i][j]+=longint'(A[t][i][k])*longint'(B[t][k][j]);
    rst_n=0; start=0;
    repeat(4) @(negedge clk); rst_n=1;
    @(negedge clk); start=1; @(negedge clk); start=0;
    $display("=== stream: %0d tiles, expect period=8 lat=%0d MCE~1.306 ===",NT,LAT_EXP);
    for(int t=0;t<NT;t++) begin
      wait(c_done>=t+1);
      bad=0;
      for(int i=0;i<N;i++) for(int j=0;j<N;j++)
        if(Cd[i][j]!==Cg[t][i][j]) begin
          if(bad<4) $display("  mismatch t%0d [%0d][%0d] got %0d exp %0d",t,i,j,Cd[i][j],Cg[t][i][j]);
          bad++;
        end
      lat=fc_arr[t]-fa_arr[t];
      if(lat!==LAT_EXP) begin $display("  lat %0d != %0d",lat,LAT_EXP); bad++; end
      per=(t>0)?(fa_arr[t]-fa_arr[t-1]):0;
      if(bad==0) begin
        tiles_ok++;
        if(t>0) $display("PASS tile %0d period=%0d lat=%0d bank=%0d MCE=%0.3f",t,per,lat,active_bank,real'(N**3)/real'(per)/real'(NMULT));
        else    $display("PASS tile %0d (first) lat=%0d bank=%0d",t,lat,active_bank);
      end else begin
        errors++;
        $display("FAIL tile %0d (%0d errors) lat=%0d",t,bad,lat);
      end
    end
    $display("=== %0d/%0d bit-exact, %0d errors : %s ===",tiles_ok,NT,errors,(errors==0)?"ALL PASS":"FAILURES");
    $finish;
  end
  initial begin #(CLKP*200000); $display("TIMEOUT"); $finish; end
endmodule
