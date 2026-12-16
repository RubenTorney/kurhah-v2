cmake_minimum_required(VERSION 3.24)
# CUDA architectures: 86 (RTX 3090, measured), 80 (A100), 89 (RTX 4090 / L40), 120a (RTX 5090 / Blackwell).
set(KURHAH_CUDA_ARCHS "86" CACHE STRING "CUDA architectures (e.g. 86, \"80;86;89\", or \"native\")")
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "${KURHAH_CUDA_ARCHS}")
endif()
list(TRANSFORM CMAKE_CUDA_ARCHITECTURES REPLACE "^(12[01])$" "\\1a")
list(TRANSFORM CMAKE_CUDA_ARCHITECTURES REPLACE "^(12[01])-(real|virtual)$" "\\1a-\\2")

project(kurhah LANGUAGES C CXX CUDA)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(KURHAH_MARCH "x86-64-v3" CACHE STRING "Host CPU -march (x86-64-v3 default for AVX2/FMA/F16C)")
if(MSVC)
  set(KURHAH_AVX2_FLAGS /arch:AVX2 /O2)
  set(KURHAH_NOCONTRACT_FLAGS /fp:precise)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W3> $<$<COMPILE_LANGUAGE:CXX>:/utf-8> $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
                      $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2> $<$<COMPILE_LANGUAGE:CXX>:/fp:precise> $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN _USE_MATH_DEFINES)
  add_link_options(/DELAYLOAD:nvcuda.dll)
  link_libraries(delayimp)
else()
  set(KURHAH_AVX2_FLAGS -mavx2 -mfma -mf16c -O3)
  set(KURHAH_NOCONTRACT_FLAGS -ffp-contract=off)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra> $<$<COMPILE_LANGUAGE:CXX>:-march=${KURHAH_MARCH}>)
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# Platform abstraction (Linux / Win32)
add_library(kurhah_platform STATIC src/platform/platform_linux.cpp src/platform/platform_win32.cpp)
target_include_directories(kurhah_platform PUBLIC src)
add_executable(kurhah-platform-check tools/platform_check.cpp)
target_link_libraries(kurhah-platform-check PRIVATE kurhah_platform)

# Vendored reference ggml CPU quantizers (MIT)
set(GQ_REF ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml_ref_cpu)
add_library(kurhah_gq_cpu STATIC
  ${GQ_REF}/src/ggml-quants.c
  ${GQ_REF}/src/ggml-cpu/quants.c
  ${GQ_REF}/src/ggml-cpu/arch/x86/quants.c
  ${GQ_REF}/src/ggml-cpu/vec.cpp
  src/gq_cpu.cpp)
target_include_directories(kurhah_gq_cpu PRIVATE ${GQ_REF}/include ${GQ_REF}/src ${GQ_REF}/src/ggml-cpu PUBLIC src)
set_source_files_properties(${GQ_REF}/src/ggml-quants.c PROPERTIES C_STANDARD 11 C_EXTENSIONS ON
  COMPILE_OPTIONS "-include;${GQ_REF}/src/gq_ref_prefix.h;-O3;-DNDEBUG;-fPIC")
set_source_files_properties(${GQ_REF}/src/ggml-cpu/quants.c ${GQ_REF}/src/ggml-cpu/arch/x86/quants.c
  PROPERTIES C_STANDARD 11 C_EXTENSIONS ON
  COMPILE_OPTIONS "-include;${GQ_REF}/src/gq_ref_prefix.h;-O3;-DNDEBUG;-fPIC;-march=${KURHAH_MARCH}")
set_source_files_properties(${GQ_REF}/src/ggml-cpu/vec.cpp PROPERTIES
  COMPILE_OPTIONS "-include;${GQ_REF}/src/gq_ref_prefix.h;-O3;-DNDEBUG;-fPIC;-march=${KURHAH_MARCH}")

# Host AVX2 CPU expert lane
set(STRATA_K ${CMAKE_CURRENT_SOURCE_DIR}/third_party/strata)
set(_gg ${STRATA_K}/llama.cpp/ggml)
add_library(kurhah_cpu STATIC
  ${STRATA_K}/src/kernels/cpu/iq_avx2.cpp
  src/cpu_kernels.cpp
  src/glm_cpu_experts.cpp
  src/ds_cpu_experts.cpp src/cpu_pool.cpp)
target_include_directories(kurhah_cpu PRIVATE ${STRATA_K}/include ${STRATA_K}/third_party/ggml PUBLIC src)
target_compile_options(kurhah_cpu PRIVATE ${KURHAH_AVX2_FLAGS})
set_source_files_properties(src/glm_cpu_experts.cpp src/ds_cpu_experts.cpp PROPERTIES COMPILE_OPTIONS "${KURHAH_NOCONTRACT_FLAGS}")
target_link_libraries(kurhah_cpu PUBLIC kurhah_gq_cpu)

# GGML/CUDA GGUF expert fallback kernels (used when running standard GGUF baselines like Unsloth UD-IQ3_XXS)
add_library(kurhah_gguf_experts STATIC src/glm_experts.cu src/glm_experts_gq.cu src/gq_mmvq.cu)
target_include_directories(kurhah_gguf_experts PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml_ref
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml_ref/shim
  ${STRATA_K}/include
  ${STRATA_K}/third_party/ggml
  PUBLIC src)
target_compile_options(kurhah_gguf_experts PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-use_fast_math>)
target_link_libraries(kurhah_gguf_experts PUBLIC CUDA::cudart)

# Minimal GGML MMQ prefill units (MIT llama.cpp) for DeepSeek-V4.1 GGUF prompt path
file(READ ${STRATA_K}/manifest.json _manifest)
string(JSON _nm LENGTH "${_manifest}" llama_cpp units)
math(EXPR _lastm "${_nm} - 1")
set(_mmq_srcs ${STRATA_K}/src/prefill/ggml_cuda_host.cu src/ggml_base_shim.cpp)
foreach(i RANGE ${_lastm})
  string(JSON _u GET "${_manifest}" llama_cpp units ${i})
  list(APPEND _mmq_srcs ${STRATA_K}/llama.cpp/${_u})
endforeach()
add_library(kurhah_mmq STATIC ${_mmq_srcs})
target_include_directories(kurhah_mmq PRIVATE ${_gg}/include ${_gg}/src ${_gg}/src/ggml-cuda PUBLIC ${STRATA_K}/include)
target_compile_options(kurhah_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
set_source_files_properties(src/ggml_base_shim.cpp PROPERTIES INCLUDE_DIRECTORIES "${_gg}/include;${_gg}/src")
target_link_libraries(kurhah_mmq PUBLIC CUDA::cudart CUDA::cuda_driver)

add_library(kurhah_ds_prefill_experts STATIC
  src/ds_prefill_experts.cu src/ds_pf_f16.cu
  src/ds_pf_mmq_iq1_s.cu src/ds_pf_mmq_iq2_xxs.cu src/ds_pf_mmq_iq2_xs.cu
  src/ds_pf_mmq_iq2_s.cu src/ds_pf_mmq_iq3_xxs.cu src/ds_pf_mmq_q2_k.cu)
target_include_directories(kurhah_ds_prefill_experts PRIVATE ${_gg}/include ${_gg}/src ${_gg}/src/ggml-cuda PUBLIC src)
target_compile_options(kurhah_ds_prefill_experts PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
target_link_libraries(kurhah_ds_prefill_experts PUBLIC kurhah_gguf_experts kurhah_mmq CUDA::cudart CUDA::cuda_driver CUDA::cublas)

# DeepSeek-V4.1-Flash-1214 core CUDA kernels (CSA attention, mHC, router, Engram, embeddings, head, sampler)
add_library(kurhah_ds_attn STATIC src/ds_attn.cu src/ds_di_cache.cu)
target_include_directories(kurhah_ds_attn PUBLIC src)
target_link_libraries(kurhah_ds_attn PUBLIC CUDA::cudart)

add_library(kurhah_ds STATIC
  src/ds_ops.cu src/ds_hc.cu src/ds_router.cu src/ds_mmvq.cu src/ds_engram.cu src/ds_head.cu src/ds_engram.cpp
  src/ds_mmvq_mc.cu src/ds_nat.cu src/ds_sampler.cu src/ds_pf_q6k_tc.cu src/ds_fused.cu src/ds_di_hc.cu)
target_include_directories(kurhah_ds PUBLIC src)
set_source_files_properties(
  src/ds_ops.cu src/ds_hc.cu src/ds_router.cu src/ds_mmvq.cu src/ds_engram.cu src/ds_head.cu
  src/ds_mmvq_mc.cu src/ds_nat.cu src/ds_pf_q6k_tc.cu src/ds_fused.cu
  PROPERTIES COMPILE_OPTIONS "-use_fast_math")
target_link_libraries(kurhah_ds PUBLIC CUDA::cudart kurhah_platform)

# TARKH001 TVQ / TKEX0001 v2 Permuted-RHT CUDA + AVX2 kernels, native multi-shard loader & router steering
add_library(kurhah_tarkh_tvq STATIC
  src/tarkh_tvq_cpu.cpp src/tarkh_tvq_cuda.cu src/tarkh_expert_file.cpp src/tarkh_router_steer.cu)
target_include_directories(kurhah_tarkh_tvq PUBLIC src)
set_source_files_properties(src/tarkh_tvq_cpu.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c;-ffp-contract=off")
set_source_files_properties(src/tarkh_tvq_cuda.cu src/tarkh_router_steer.cu PROPERTIES COMPILE_OPTIONS "-use_fast_math")
target_link_libraries(kurhah_tarkh_tvq PUBLIC CUDA::cudart kurhah_platform kurhah_cpu)

add_library(kurhah_ds_dspark_budget STATIC src/ds_dspark_budget.cpp)
target_include_directories(kurhah_ds_dspark_budget PUBLIC src)

# Unified DeepSeek-V4.1-Flash-1214 Runtime Library
add_library(kurhah_core STATIC
  src/gguf.cpp src/model_desc.cpp src/arena.cpp src/direct_file.cpp src/ram_plan.cpp src/disk_tier.cpp
  src/vram_budget.cpp src/expert_cache.cpp src/lookup_draft.cpp src/routing_trace.cpp
  src/ds_desc.cpp src/ds_model.cpp src/ds_window.cpp src/ds_prefill.cpp src/ds_cpu_layer.cpp
  src/kernels.cu src/ds_win_ops.cu src/ds_dspark.cu)
target_include_directories(kurhah_core PUBLIC src PRIVATE ${STRATA_K}/include)
target_link_libraries(kurhah_core PUBLIC
  kurhah_platform kurhah_cpu kurhah_ds kurhah_ds_attn kurhah_tarkh_tvq
  kurhah_ds_prefill_experts kurhah_ds_dspark_budget CUDA::cudart CUDA::cublas Threads::Threads)

# Executables
add_executable(kurhah-inspect tools/inspect.cpp)
target_link_libraries(kurhah-inspect PRIVATE kurhah_core)

add_executable(kurhah-serve tools/serve.cpp)
target_link_libraries(kurhah-serve PRIVATE kurhah_core)
file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/VERSION KURHAH_VERSION_STR LIMIT_COUNT 1)
target_compile_definitions(kurhah-serve PRIVATE KURHAH_VERSION="${KURHAH_VERSION_STR}")
