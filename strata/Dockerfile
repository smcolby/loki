# Strata built for one AMD GPU architecture from a pinned commit, using AMD's TheRock ROCm wheels
FROM docker.io/library/ubuntu:24.04 AS build

ARG GPU_TARGETS=gfx1100
ARG ROCM_VERSION=7.10.0a20251120

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl git libatomic1 python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*

# Fetch only the pinned commit
ARG STRATA_REF
WORKDIR /opt/strata
RUN test -n "${STRATA_REF}" || { echo "STRATA_REF is empty; run loki setup to write .env" >&2; exit 1; }
RUN git init -q . \
    && git remote add origin https://github.com/Niko1221/Strata.git \
    && git fetch -q --depth 1 origin "${STRATA_REF}" \
    && git checkout -q FETCH_HEAD

# Install ROCm into the venv and compile flash_next plus CPU/HIP vision readers
WORKDIR /opt/strata/terminal
ENV STRATA_ROCM_VERSION=${ROCM_VERSION}
RUN python3 -m venv .venv \
    && .venv/bin/pip install --no-cache-dir --quiet -r requirements.txt -r requirements-build.txt \
    && .venv/bin/python -c "import setup; setup.build_engine_hip({'arch': '${GPU_TARGETS}'}, setup.get_llama_cpp(), vision='gpu')" \
    && test -x engine/strata \
    && test -x engine/strata-vision \
    && test -x engine/strata-vision-hip

# Compile the q4_lite geometry binary (Qwen4-35B-A3B) against the same ROCm venv
RUN .venv/bin/python -c "\
import os, shutil, setup; \
from pathlib import Path; \
arch = '${GPU_TARGETS}'; \
root, dirs = setup.rocm_root([arch]); \
libs = [str(Path(d).parent) for d in dirs[1:]]; \
bitcode = next((p for p in (root / 'lib/llvm/amdgcn/bitcode', root / 'amdgcn/bitcode') if p.is_dir()), root / 'amdgcn/bitcode'); \
os.environ.update({'HIP_PLATFORM': 'amd', 'HIP_COMPILER': 'clang', 'HIP_RUNTIME': 'rocclr', 'ROCM_PATH': str(root), 'HIP_PATH': str(root)}); \
os.environ['LD_LIBRARY_PATH'] = os.pathsep.join(dirs + [os.environ.get('LD_LIBRARY_PATH', '')]).rstrip(os.pathsep); \
os.environ['PATH'] = os.pathsep.join([str(root / 'bin'), str(setup.rocm_clang(root).parent), os.environ.get('PATH', '')]); \
floor = setup.cpu_floor(setup.cpu_info()[1]); \
build_q4 = setup.ROOT / 'build-hip-q4_lite'; \
setup.cmake_build(setup.engine_src(), build_q4, 'strata', [ \
    '-DSTRATA_ENABLE_HIP=ON', '-DSTRATA_ENABLE_CUDA=OFF', '-DSTRATA_BUILD_TESTS=OFF', \
    '-DSTRATA_GEOMETRY=q4_lite', '-DSTRATA_Q6K_EXPERTS=ON', \
    f'-DCMAKE_HIP_ARCHITECTURES={arch}', \
    f'-DCMAKE_HIP_COMPILER={setup.rocm_clang(root)}', \
    f'-DCMAKE_HIP_COMPILER_ROCM_ROOT={root}', \
    '-DCMAKE_PREFIX_PATH=' + ';'.join([str(root), *libs]), \
    f'-DCMAKE_HIP_FLAGS=-isystem {root}/include --rocm-path={root} --rocm-device-lib-path={bitcode}', \
    *setup.hip_host_compiler_defs(root), \
    *setup.isa_floor_defs(floor, build_q4, {}), \
], None, ''); \
q4_dir = setup.ROOT / 'engine/q4_lite'; \
q4_dir.mkdir(parents=True, exist_ok=True); \
shutil.copy2(build_q4 / setup.EXE, q4_dir / setup.EXE)" \
    && test -x engine/q4_lite/strata

# Stage the engines, vision readers, server sources, ROCm libraries, and GPU BLAS kernels
RUN SDK=$(.venv/bin/rocm-sdk path --root) \
    && LIBS=$(find .venv/lib -maxdepth 4 -type d -path '*_rocm_sdk_libraries_*/lib') \
    && { test -d "$LIBS" || { echo "no ROCm libraries package for ${GPU_TARGETS} in .venv" >&2; exit 1; }; } \
    && mkdir -p /out/lib /out/engine/q4_lite /out/terminal \
    && cp engine/strata engine/strata-vision engine/strata-vision-hip engine/BUILD.json /out/engine/ \
    && cp engine/q4_lite/strata /out/engine/q4_lite/ \
    && tar --exclude=./.venv --exclude=./engine --exclude=./tests --exclude='./build-*' -cf - . | tar -xf - -C /out/terminal \
    && .venv/bin/python -c "import setup, shutil; t = setup.hipblaslt_table('${GPU_TARGETS}', setup.rocm_root('${GPU_TARGETS}')[1]); t and shutil.copy(t, '/out/hipblaslt-tuning.txt')" \
    && DLOPENED="$SDK/lib/libamd_comgr.so.3 $SDK/lib/libhiprtc.so.7 $SDK/lib/libhiprtc-builtins.so.7" \
    && BINS="engine/strata engine/q4_lite/strata engine/strata-vision engine/strata-vision-hip" \
    && for lib in $DLOPENED $(for f in $BINS $DLOPENED; do \
               LD_LIBRARY_PATH="$SDK/lib:$SDK/lib/llvm/lib:$LIBS" ldd "$f" | awk '$3 ~ /\.venv/ {print $3}'; \
           done | sort -u); do \
           cp -L "$lib" /out/lib/; \
       done \
    && cp -r "$LIBS/rocblas" "$LIBS/hipblaslt" /out/lib/

FROM docker.io/library/ubuntu:24.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl libatomic1 libgomp1 python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /out /opt/strata
WORKDIR /opt/strata

# Fail the build if any engine, vision reader, or staged library has an unresolved dependency
RUN missing=$(for f in engine/strata engine/q4_lite/strata engine/strata-vision engine/strata-vision-hip lib/*.so*; do \
                  LD_LIBRARY_PATH=/opt/strata/lib ldd "$f" | grep "not found" | sed "s|^|$f: |"; \
              done) \
    && { test -z "$missing" || { echo "$missing" >&2; exit 1; }; }
RUN python3 -m venv .venv && .venv/bin/pip install --no-cache-dir --quiet -r terminal/requirements.txt
COPY entrypoint.py /opt/strata/entrypoint.py

ENV PYTHONUNBUFFERED=1 \
    ROCBLAS_TENSILE_LIBPATH=/opt/strata/lib/rocblas/library \
    HIPBLASLT_TENSILE_LIBPATH=/opt/strata/lib/hipblaslt/library

# The model loads on the first request, so the server answers health checks right away
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD curl -sf http://localhost:8080/health || exit 1

ENTRYPOINT [".venv/bin/python", "/opt/strata/entrypoint.py"]
