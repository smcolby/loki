# Pyroclast built for one AMD GPU architecture from a pinned commit,
# run on demand by an async supervisor that frees VRAM and pinned RAM on unload
ARG ROCM_VERSION=7.2.4

FROM docker.io/rocm/dev-ubuntu-24.04:${ROCM_VERSION}-complete AS build

ARG PYROCLAST_REF
ARG GPU_TARGETS=gfx1100
ARG PYROCLAST_KERNELS=nemochonk,nemochonka,nemochonki,nemochonkm,probe

ENV PYROCLAST_ROCM=/opt/rocm \
    RUSTUP_HOME=/opt/rustup \
    CARGO_HOME=/opt/cargo \
    PATH=/opt/cargo/bin:$PATH

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates curl git \
    && rm -rf /var/lib/apt/lists/* \
    && curl -sSfL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none

# Fetch only the pinned Pyroclast commit and install the toolchain pinned by its rust-toolchain file
WORKDIR /build
RUN test -n "${PYROCLAST_REF}" || { echo "PYROCLAST_REF is empty; run loki start to write compose.engines.yaml" >&2; exit 1; }
RUN git init -q . \
    && git remote add origin https://github.com/AlienTekOrigin/Pyroclast.git \
    && git fetch -q --depth 1 origin "${PYROCLAST_REF}" \
    && git checkout -q FETCH_HEAD \
    && rustup toolchain install

# Compile Pyroclast kernels for the configured AMD architecture and model family
RUN PYROCLAST_CHIPS="${GPU_TARGETS}" \
    PYROCLAST_KERNELS="${PYROCLAST_KERNELS}" \
    cargo build --release

# Stage the ROCm runtime libraries required by the Pyroclast binary
RUN mkdir -p /runtime/opt/rocm/lib \
    && cp -a /opt/rocm/lib/libamdhip64.so* /opt/rocm/lib/libhsa-runtime64.so* /opt/rocm/lib/libamd_comgr.so* /runtime/opt/rocm/lib/ \
    && for extra in /opt/rocm/lib/libhsa-amd-aqlprofile64.so* /opt/rocm/lib/librocprofiler-register.so* /opt/rocm/lib/librocm_kpack.so*; do \
           if [ -e "$extra" ]; then cp -a "$extra" /runtime/opt/rocm/lib/; fi; \
       done \
    && for lib in $(ldd /runtime/opt/rocm/lib/*.so* 2>/dev/null | awk '$3 ~ /^\/opt\/rocm/ {print $3}' | sort -u); do \
           cp -L --update=none "$lib" /runtime/opt/rocm/lib/; \
       done

FROM docker.io/library/ubuntu:24.04

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        curl libdrm-amdgpu1 libdrm2 libelf1t64 libnuma1 python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/pyroclast
COPY requirements.txt .
RUN pip3 install --no-cache-dir --quiet --break-system-packages -r requirements.txt

ENV PYTHONUNBUFFERED=1 \
    PYROCLAST_ROCM=/opt/rocm \
    PYROCLAST_NOTES=/notes \
    LD_LIBRARY_PATH=/opt/rocm/lib

COPY --from=build /runtime/opt/rocm/lib /opt/rocm/lib
COPY --from=build /build/target/release/pyroclast /usr/local/bin/pyroclast
COPY pyroclast_supervisor.py /opt/pyroclast/pyroclast_supervisor.py

# Fail the build if any staged library or binary is missing a shared dependency
RUN missing="$(ldd /usr/local/bin/pyroclast /opt/rocm/lib/*.so* 2>&1 | grep 'not found' || true)" \
    && if [ -n "$missing" ]; then echo "$missing" >&2; exit 1; fi \
    && mkdir -m 1777 /notes

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s CMD curl -sf http://localhost:8080/health || exit 1

ENTRYPOINT ["python3", "/opt/pyroclast/pyroclast_supervisor.py"]
