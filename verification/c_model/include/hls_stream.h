// Minimal stand-in for Vitis HLS <hls_stream.h>, enough to run the tinychat_core C model with plain g++
// (no Vitis install needed). Sequential C execution: a stream is an unbounded FIFO, as in Vitis C-sim.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <deque>

namespace hls {
template <typename T, int DEPTH = 0> class stream;

template <typename T> class stream<T, 0> {
  public:
    stream() {}
    explicit stream(const char *) {}
    void write(const T &v) { q_.push_back(v); }
    T read() {
        if (q_.empty()) { fprintf(stderr, "hls::stream read from an empty stream\n"); abort(); }
        T v = q_.front();
        q_.pop_front();
        return v;
    }
    bool empty() const { return q_.empty(); }
    bool full() const { return false; }
    size_t size() const { return q_.size(); }

  private:
    std::deque<T> q_;
};

template <typename T, int DEPTH> class stream : public stream<T, 0> {
  public:
    stream() {}
    explicit stream(const char *n) : stream<T, 0>(n) {}
};
}  // namespace hls
