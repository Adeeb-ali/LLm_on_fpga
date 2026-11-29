// ==============================================================
// Vitis HLS - High-Level Synthesis from C, C++ and OpenCL v2026.1 (64-bit)
// Tool Version Limit: 2026.06
// Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
// Copyright 2022-2026 Advanced Micro Devices, Inc. All Rights Reserved.
// 
// ==============================================================
// control
// 0x00 : Control signals
//        bit 0  - ap_start (Read/Write/COH)
//        bit 1  - ap_done (Read/COR)
//        bit 2  - ap_idle (Read)
//        bit 3  - ap_ready (Read/COR)
//        bit 7  - auto_restart (Read/Write)
//        bit 9  - interrupt (Read)
//        others - reserved
// 0x04 : Global Interrupt Enable Register
//        bit 0  - Global Interrupt Enable (Read/Write)
//        others - reserved
// 0x08 : IP Interrupt Enable Register (Read/Write)
//        bit 0 - enable ap_done interrupt (Read/Write)
//        bit 1 - enable ap_ready interrupt (Read/Write)
//        others - reserved
// 0x0c : IP Interrupt Status Register (Read/TOW)
//        bit 0 - ap_done (Read/TOW)
//        bit 1 - ap_ready (Read/TOW)
//        others - reserved
// 0x10 : Data signal of wA
//        bit 31~0 - wA[31:0] (Read/Write)
// 0x14 : Data signal of wA
//        bit 31~0 - wA[63:32] (Read/Write)
// 0x18 : reserved
// 0x1c : Data signal of wB
//        bit 31~0 - wB[31:0] (Read/Write)
// 0x20 : Data signal of wB
//        bit 31~0 - wB[63:32] (Read/Write)
// 0x24 : reserved
// 0x28 : Data signal of xA
//        bit 31~0 - xA[31:0] (Read/Write)
// 0x2c : Data signal of xA
//        bit 31~0 - xA[63:32] (Read/Write)
// 0x30 : reserved
// 0x34 : Data signal of xB
//        bit 31~0 - xB[31:0] (Read/Write)
// 0x38 : Data signal of xB
//        bit 31~0 - xB[63:32] (Read/Write)
// 0x3c : reserved
// 0x40 : Data signal of yA
//        bit 31~0 - yA[31:0] (Read/Write)
// 0x44 : Data signal of yA
//        bit 31~0 - yA[63:32] (Read/Write)
// 0x48 : reserved
// 0x4c : Data signal of yB
//        bit 31~0 - yB[31:0] (Read/Write)
// 0x50 : Data signal of yB
//        bit 31~0 - yB[63:32] (Read/Write)
// 0x54 : reserved
// 0x58 : Data signal of rowsA
//        bit 31~0 - rowsA[31:0] (Read/Write)
// 0x5c : reserved
// 0x60 : Data signal of rowsB
//        bit 31~0 - rowsB[31:0] (Read/Write)
// 0x64 : reserved
// 0x68 : Data signal of cols
//        bit 31~0 - cols[31:0] (Read/Write)
// 0x6c : reserved
// 0x70 : Data signal of bits
//        bit 31~0 - bits[31:0] (Read/Write)
// 0x74 : reserved
// (SC = Self Clear, COR = Clear on Read, TOW = Toggle on Write, COH = Clear on Handshake)

#define XTINYCHAT_GEMV_CONTROL_ADDR_AP_CTRL    0x00
#define XTINYCHAT_GEMV_CONTROL_ADDR_GIE        0x04
#define XTINYCHAT_GEMV_CONTROL_ADDR_IER        0x08
#define XTINYCHAT_GEMV_CONTROL_ADDR_ISR        0x0c
#define XTINYCHAT_GEMV_CONTROL_ADDR_WA_DATA    0x10
#define XTINYCHAT_GEMV_CONTROL_BITS_WA_DATA    64
#define XTINYCHAT_GEMV_CONTROL_ADDR_WB_DATA    0x1c
#define XTINYCHAT_GEMV_CONTROL_BITS_WB_DATA    64
#define XTINYCHAT_GEMV_CONTROL_ADDR_XA_DATA    0x28
#define XTINYCHAT_GEMV_CONTROL_BITS_XA_DATA    64
#define XTINYCHAT_GEMV_CONTROL_ADDR_XB_DATA    0x34
#define XTINYCHAT_GEMV_CONTROL_BITS_XB_DATA    64
#define XTINYCHAT_GEMV_CONTROL_ADDR_YA_DATA    0x40
#define XTINYCHAT_GEMV_CONTROL_BITS_YA_DATA    64
#define XTINYCHAT_GEMV_CONTROL_ADDR_YB_DATA    0x4c
#define XTINYCHAT_GEMV_CONTROL_BITS_YB_DATA    64
#define XTINYCHAT_GEMV_CONTROL_ADDR_ROWSA_DATA 0x58
#define XTINYCHAT_GEMV_CONTROL_BITS_ROWSA_DATA 32
#define XTINYCHAT_GEMV_CONTROL_ADDR_ROWSB_DATA 0x60
#define XTINYCHAT_GEMV_CONTROL_BITS_ROWSB_DATA 32
#define XTINYCHAT_GEMV_CONTROL_ADDR_COLS_DATA  0x68
#define XTINYCHAT_GEMV_CONTROL_BITS_COLS_DATA  32
#define XTINYCHAT_GEMV_CONTROL_ADDR_BITS_DATA  0x70
#define XTINYCHAT_GEMV_CONTROL_BITS_BITS_DATA  32

