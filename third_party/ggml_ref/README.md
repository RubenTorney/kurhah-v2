# Vendored ggml quant dots

`vecdotq.cuh` and `ggml-common.h` are from llama.cpp `1cbfdd014` (MIT). `LICENSE` is that tree's license. `shim/ggml.h` is the small include the generic MMVQ kernel needs so it does not pull the rest of ggml. The bitwise check still links the real `libggml-cuda`.
