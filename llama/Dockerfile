# llama-server and llama-bench built with stew675/llama-cpp-rdna-boosts for one AMD GPU architecture
ARG ROCM_VERSION=7.2.4

FROM docker.io/rocm/dev-ubuntu-24.04:${ROCM_VERSION}-complete AS build

ARG LLAMA_CPP_REF
ARG RDNA_BOOSTS_REF
ARG GPU_TARGETS=gfx1100

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates cmake git jq ninja-build \
    && rm -rf /var/lib/apt/lists/*

# Fetch upstream llama.cpp and apply the pinned rdna-boosts patch series
WORKDIR /src
RUN test -n "${LLAMA_CPP_REF}" || { echo "LLAMA_CPP_REF is empty; run loki setup to write .env" >&2; exit 1; }
RUN test -n "${RDNA_BOOSTS_REF}" || { echo "RDNA_BOOSTS_REF is empty; run loki setup to write .env" >&2; exit 1; }
RUN git init -q . \
    && git remote add origin https://github.com/ggml-org/llama.cpp.git \
    && git fetch -q --depth 1 origin "${LLAMA_CPP_REF}" \
    && git checkout -q FETCH_HEAD \
    && git init -q /tmp/rdna-boosts \
    && git -C /tmp/rdna-boosts remote add origin https://github.com/stew675/llama-cpp-rdna-boosts.git \
    && git -C /tmp/rdna-boosts fetch -q --depth 1 origin "${RDNA_BOOSTS_REF}" \
    && git -C /tmp/rdna-boosts checkout -q FETCH_HEAD \
    && bash /tmp/rdna-boosts/scripts/apply-all.sh /src /tmp/rdna-boosts \
    && rm -rf /tmp/rdna-boosts

# Compile against the HIP backend with RCCL for the target architecture only
RUN HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
    cmake -S . -B build -G Ninja \
        -DGGML_HIP=ON \
        -DGGML_HIP_RCCL=ON \
        -DGGML_HIP_NO_VMM=ON \
        -DGGML_CUDA_FA_QUANTS="q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;f8_e4m3-f8_e4m3" \
        -DGPU_TARGETS="${GPU_TARGETS}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DLLAMA_CURL=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
    && cmake --build build --target llama-server llama-bench

# Stage binaries, shared libraries, RCCL, and the ROCm runtime dependencies they link against
RUN mkdir -p /out/bin /out/lib \
    && cp build/bin/llama-server build/bin/llama-bench /out/bin/ \
    && cp -P build/bin/*.so* /out/lib/ \
    && find build -name 'libggml-multi-ar*.so*' -exec cp -P {} /out/lib/ \; \
    && for extra in /opt/rocm/lib/librccl.so*; do \
           if [ -e "$extra" ]; then cp -P "$extra" /out/lib/; fi; \
       done \
    && for pass in 1 2; do \
           for lib in $(ldd /out/bin/* /out/lib/*.so* 2>/dev/null | awk '$3 ~ /^\/opt\/rocm/ {print $3}' | sort -u); do \
               cp -L --update=none "$lib" /out/lib/; \
           done; \
       done \
    && cp -r /opt/rocm/lib/rocblas /opt/rocm/lib/hipblaslt /out/lib/

# Drop BLAS kernels built for other architectures (about 4.5GB)
RUN find /out/lib/rocblas /out/lib/hipblaslt -type f -name '*gfx*' ! -name "*${GPU_TARGETS}*" -delete

FROM docker.io/library/ubuntu:24.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl libdrm-amdgpu1 libdrm2 libelf1t64 libgomp1 libnuma1 libzstd1 zlib1g \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /out /opt/llama

ENV LD_LIBRARY_PATH=/opt/llama/lib \
    ROCBLAS_TENSILE_LIBPATH=/opt/llama/lib/rocblas/library \
    HIPBLASLT_TENSILE_LIBPATH=/opt/llama/lib/hipblaslt/library

# Fail the image build if any staged binary or library has an unresolved runtime dependency
RUN missing="$(ldd /opt/llama/bin/llama-server /opt/llama/bin/llama-bench /opt/llama/lib/*.so* 2>&1 | grep 'not found' || true)" \
    && if [ -n "$missing" ]; then echo "$missing" >&2; exit 1; fi

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD curl -sf http://localhost:8080/health || exit 1

ENTRYPOINT ["/opt/llama/bin/llama-server"]
