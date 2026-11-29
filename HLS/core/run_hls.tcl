# TinyChat-Z2 v2 core: C-sim -> synthesis -> IP export with Vivado OOC implementation
# Run from tinyLLM/HLS/core:   vitis-run --mode hls --tcl run_hls.tcl      (env STEPS selects steps)
set steps [expr {[info exists ::env(STEPS)] ? $::env(STEPS) : "csim synth export"}]
set npos  [expr {[info exists ::env(NPOS)] ? $::env(NPOS) : "8"}]

open_project -reset proj_core
set_top tinychat_core
add_files core.cpp
add_files -tb tb_core.cpp
open_solution -reset sol1 -flow_target vivado
set_part xc7z020clg400-1
create_clock -period 6.667 -name default
set_clock_uncertainty 12.5%
config_export -format ip_catalog -rtl verilog -vendor tinychat -library hls -ipname tinychat_core -version 2.2

if {[lsearch $steps csim] >= 0}   { csim_design -argv $npos }
if {[lsearch $steps synth] >= 0}  { csynth_design }
if {[lsearch $steps export] >= 0} { export_design -flow impl -format ip_catalog }
exit
