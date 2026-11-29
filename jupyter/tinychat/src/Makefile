# Build the ARM library on the PYNQ-Z2 (Cortex-A9, NEON)
CFLAGS = -O3 -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard -fPIC -Wall -Wno-unused-function -Wno-unused-result

libtinychat.so: tinychat_arm.c golden.c tables.h
	gcc $(CFLAGS) -shared -o $@ tinychat_arm.c

clean:
	rm -f libtinychat.so
