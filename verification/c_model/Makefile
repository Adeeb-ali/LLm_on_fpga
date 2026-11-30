# make AP_INC=<Vitis>/include to use the Vitis headers instead of ap_int/
CORE   := ../../HLS/core
AP_INC ?= ap_int/include
CXXFLAGS := -O2 -std=c++14 -w -Iinclude -I$(CORE) -I$(AP_INC)

run_model: run_model.cpp $(CORE)/core.cpp $(CORE)/core.h $(CORE)/tables.h | $(AP_INC)/ap_int.h
	$(CXX) $(CXXFLAGS) -o $@ run_model.cpp $(CORE)/core.cpp

ap_int/include/ap_int.h:
	git clone -q https://github.com/Xilinx/HLS_arbitrary_Precision_Types.git ap_int
	git -C ap_int checkout -q 200a9aecaadf471592558540dc5a88256cbf880f

headers: ap_int/include/ap_int.h

clean:
	rm -f run_model

.PHONY: headers clean
