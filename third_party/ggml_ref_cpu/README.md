# ggml reference CPU sources (vendored, MIT)

Source: llama.cpp commit `1cbfdd014`, tree `ggml/` (the ggml revision of the DeepSeek V4.1 reference build).
Licence: MIT, `LICENSE` in this directory (copy of llama.cpp `LICENSE`, "Copyright (c) 2023-2026 The ggml authors").

Used by `kurhah/src/gq_cpu.cpp` (type-generic exact CPU dot tier, piece P4) and `kurhah/tools/gq_cpu_check.cpp`.
Built by `kurhah/CMakeLists.txt` (block `# gq: P4`) as `kurhah_gq_cpu`.

## Files (sha256 of the vendored copy; each is byte-identical to the file of the same name at 1cbfdd014)

| path | sha256 |
|---|---|
| include/ggml.h | b2c45c771bd05086df7bf84306f2cc6ba01e1480cded9de25d58784d7c2a1a98 |
| include/ggml-alloc.h | d114067f9099c4a0e2bbc0625c676d4894d9cf0ea27168ee072c7de0e71bb51d |
| include/ggml-backend.h | 0e5e8e1f16d11ebbf501e38bc6705d79eee819b5f0b17476533f2100ed9674e2 |
| include/ggml-cpu.h | 316279e004cdeb8e6ef78599acb602bf79a8abdf897fed9fd1914808c1518c6e |
| include/gguf.h | e56714aab702e5ce62ee587a409643c08f7e93e8fbb77f48ef7cc85075f96fa4 |
| src/ggml-common.h | 234523280de058a0dd6bbb63b8db72999cc21aad635205dc3051b11030eabdf4 |
| src/ggml-impl.h | 7bb6f965854445fc53206300931e5b45bbea8e878f2858a858995720f300fd31 |
| src/ggml-quants.h | bfafbb1afd30ed26c4796c528e5a3497e3c13e063dbddce59ffba7bf4d4e21cb |
| src/ggml-quants.c | 88de76f949aff3fbaa2a9b351ff4b8d2d7bd5a32cc2f9e23984201f80050a04f |
| src/ggml-cpu/ggml-cpu-impl.h | fd3e46b3e95c8aadda96f17ed13a4a2e83d122d7108c5b56951c80cc29224950 |
| src/ggml-cpu/quants.h | 918d6755b3e601ec7bb83c7dbf1d73304490651ccbb4072b0d31a2b45df751da |
| src/ggml-cpu/quants.c | a61f1011e49d05b5f99d352b158d5b8e36cf008294bb0db309f72bdd7f1d4e35 |
| src/ggml-cpu/arch-fallback.h | 92bb73c53e12b10a19facaea987335802dbf9333ec3e8cc7f9cf900c58475afb |
| src/ggml-cpu/simd-mappings.h | eb263a3a86febdc4b430c1f441df1fb413dbcff96590c344cebbf637e400207e |
| src/ggml-cpu/vec.h | 885a50e405f20f75ea70cb7fb062934812beffc9229ddb56a003aa150163d2fa |
| src/ggml-cpu/vec.cpp | 31e43ec66a1e2920a549dd2f71e6ce474e68f2fc298c4d2942404ca327e763d1 |
| src/ggml-cpu/arch/x86/quants.c | 777d0a4c1caf0e5b2589e8e77eb376a10691155deb5589d981838f9fef286c52 |

Not vendored (a generated header, see below): `src/gq_ref_prefix.h`, sha256 caadbe94c1bcc33c8a50c6441cd846aa140765ee7121ed592af0460d42338339.
`LICENSE`: sha256 94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d.

## Modifications

- None to the sources. The only addition is `src/gq_ref_prefix.h`: a list of `#define name gq_name` for every global
  name the vendored translation units define (165 names: the output of `nm -g --defined-only` on their objects). It is
  force-included (`-include`) in each vendored file, so the objects export `gq_*` symbols and cannot collide with
  libggml-*.so or another ggml copy in the same process. Regenerate it (same list) if the vendored set changes.
- `include/` holds the headers the sources include (ggml.h, ggml-backend.h, ggml-alloc.h, ggml-cpu.h, gguf.h), not the rest of ggml.

## Build (must match the reference's numerics, see the comment block in kurhah/CMakeLists.txt)

- `arch/x86/quants.c`, `ggml-cpu/quants.c`, `ggml-cpu/vec.cpp`: C gnu11 / C++ gnu++17, `-O3 -DNDEBUG -march=x86-64-v3`
  (AVX2, FMA, F16C, BMI2 as the reference's `-march=native` on an AVX2 host), GCC default `-ffp-contract`.
  The reference's libggml-cpu.so was built the same way (`-march=native`, GCC 13.3).
- `ggml-quants.c`: no `-march`, as the reference's libggml-base.so (baseline x86-64, no FMA). It holds
  `quantize_row_q8_K_ref`, which the Q8_K activation uses; contracting its `iscale*x + 12582912` into an FMA changes
  rounding for some inputs (found by tools/gq_cpu_check.cpp, which compares with the real library).

## Checks

`kurhah-gq-cpu-check` (built with `-DKURHAH_DS_GGML_LIB=<reference build/bin>`) compares, for every type of the tier,
the activation quantizer, one row dot and whole-matrix gemv against the real libggml-cpu.so, memcmp, no tolerance.
