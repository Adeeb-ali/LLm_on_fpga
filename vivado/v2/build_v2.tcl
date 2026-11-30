# vivado -mode batch -source build_v2.tcl   (needs the tinychat_core 2.2 IP under HLS/)
set here [file normalize [file dirname [info script]]]
set hls  [file normalize $here/../../HLS]
set out  $here/build_v2

create_project tinychat_v2 $out -part xc7z020clg400-1 -force
set_property ip_repo_paths $hls [current_project]
update_ip_catalog
if {[llength [get_ipdefs -filter {VLNV == tinychat:hls:tinychat_core:2.2}]] == 0} {
    error "tinychat_core 2.2 IP not found under $hls (run HLS/core/run_hls.tcl or unzip HLS/ip/tinychat_hls_tinychat_core_2_2.zip)"
}

source $here/design_1_v2.tcl
validate_bd_design
save_bd_design
set bd [get_files design_1.bd]
add_files -norecurse [make_wrapper -files $bd -top]
set_property top design_1_wrapper [current_fileset]
generate_target all $bd

launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} { error "implementation failed" }

file copy -force $out/tinychat_v2.runs/impl_1/design_1_wrapper.bit $out/tinychat_v2.bit
file copy -force $out/tinychat_v2.gen/sources_1/bd/design_1/hw_handoff/design_1.hwh $out/tinychat_v2.hwh
open_run impl_1
report_timing_summary -file $out/timing_summary.rpt
report_utilization -file $out/utilization.rpt
puts "DONE: $out/tinychat_v2.bit + .hwh"
