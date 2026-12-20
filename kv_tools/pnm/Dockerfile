# Adds the fused HSTUAttention op to an ONNXim image built from the project's own Dockerfile at commit 8599bee.
#     docker build --build-arg BASE=<that image> -t <new image> kv_tools/pnm
# Only the new op and the factory patch are compiled; everything else is reused from the base image.
ARG BASE
FROM ${BASE}

COPY HSTUAttention.h HSTUAttention.cc /workspace/ONNXim/src/operations/
COPY OperationFactory.patch /tmp/OperationFactory.patch

WORKDIR /workspace/ONNXim
# cmake must run again: src/CMakeLists.txt collects sources with GLOB_RECURSE at configure time.
RUN git apply --verbose /tmp/OperationFactory.patch \
 && cd build \
 && cmake .. > /tmp/cmake.log \
 && make -j"$(nproc)" Simulator \
 && ls -l bin/Simulator
