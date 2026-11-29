# TinyChat-Z2 GEMV engine: C-sim -> synthesis -> co-sim -> IP export (+ Vivado OOC implementation for real resources/timing)
# Run from tinyLLM/HLS/gemv:   vitis-run --mode hls --tcl run_hls.tcl
# Steps can be limited with env STEPS (e.g. STEPS="csim synth")
set steps [expr {[info exists ::env(STEPS)] ? $::env(STEPS) : "csim synth cosim export"}]
set sw [file normalize ../../software_work]

open_project -reset proj_gemv
set_top tinychat_gemv
add_files gemv.cpp
add_files -tb tb_gemv.cpp
open_solution -reset sol1 -flow_target vivado
set_part xc7z020clg400-1
create_clock -period 6.667 -name default
set_clock_uncertainty 12.5%
config_export -format ip_catalog -rtl verilog -vendor tinychat -library hls -ipname tinychat_gemv -version 1.0

if {[lsearch $steps csim] >= 0}   { csim_design }
if {[lsearch $steps synth] >= 0}  { csynth_design }
if {[lsearch $steps cosim] >= 0}  { cosim_design -argv small -trace_level none }
if {[lsearch $steps export] >= 0} { export_design -flow impl -format ip_catalog }
exit
