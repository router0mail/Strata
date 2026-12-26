#!/bin/bash
# takes the probe's sources from the helper branch's tree: sync.sh TREE
set -e; cd "$(dirname "$0")"; T=${1:?tree}/engine; rm -rf engine; mkdir -p engine/include/strata/core engine/src/core engine/tests/core
cp $T/include/strata/core/remote_{shm,shm_block,pipe}.hpp engine/include/strata/core/; cp -r $T/include/strata/hip_compat engine/include/strata/; cp $T/src/core/remote_{pipe_kernels.cuh,shm_host.cpp} engine/src/core/
cp $T/tests/core/{remote_shm_test.cpp,rshm_probe.cu} engine/tests/core/; cp $T/../LICENSE .; mkdir -p tools; cp $T/../terminal/tools/hip/dll_closure.py tools/; git -C $T log -1 --format='sources: %h' > SOURCES.txt
