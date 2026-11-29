// TinyChat-Z2 GEMV engine (HLS block H2) -- bit-exact with software_work/golden (docs/fixed_point_spec.md §4)
#pragma once
#include <ap_int.h>

typedef ap_uint<64> word_t;   // one AXI beat (HP port width)

#define MAX_COLS 1536          // widest input (down_proj)
#define MAX_G (MAX_COLS / 32)  // groups per row

// One call computes y = W x for one matrix, split over two HP ports:
//   port A: rows [0, rowsA)          weights wA, activation xA, output yA
//   port B: rows [rowsA, rowsA+rowsB) weights wB, activation xB, output yB
// w*  : matrix rows in DDR-image format (scale block + code block per row, see weight_writer.py)
// x*  : activation buffer: cols/8 words of INT8 codes, then ceil(G/4) words of scales
//       (group g in bits [16(g%4) .. 16(g%4)+15]: low byte = mantissa m, high byte = exponent e, signed)
//       (xA and xB normally point at the same buffer)
// y*  : int32 outputs, V format
// bits: 8 or 4 (runtime field from the matrix header)
void tinychat_gemv(const word_t *wA, const word_t *wB, const word_t *xA, const word_t *xB,
                   ap_int<32> *yA, ap_int<32> *yB,
                   unsigned rowsA, unsigned rowsB, unsigned cols, unsigned bits);
