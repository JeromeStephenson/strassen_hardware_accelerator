SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL_DIR ?= ../rtl
VERILOG_SOURCES = \
  $(RTL_DIR)/mxu_if_pkg.sv $(RTL_DIR)/strassen_pre.sv $(RTL_DIR)/strassen_post.sv \
  $(RTL_DIR)/mm_ws_systolic.sv $(RTL_DIR)/mm_ws_systolic_dbuf.sv \
  $(RTL_DIR)/smm1_cores.sv $(RTL_DIR)/smm1_cores_dbuf.sv \
  $(RTL_DIR)/smm1_core.sv $(RTL_DIR)/smm1_core_dbuf.sv \
  $(RTL_DIR)/smm1_top.sv $(RTL_DIR)/smm2_top.sv $(RTL_DIR)/smm2_top_dbuf.sv \
  $(RTL_DIR)/smm_mxu_flags.sv
TOPLEVEL = smm_mxu_flags
MODULE = tb_smm_cocotb
EXTRA_ARGS += --timescale 1ns/1ps -Wno-fatal
# optional internal-register visibility (Verilator 5):
# EXTRA_ARGS += --public-flat-rw
export PYTHONPATH := $(abspath ..):$(PYTHONPATH)
include $(shell cocotb-config --makefiles)/Makefile.sim
