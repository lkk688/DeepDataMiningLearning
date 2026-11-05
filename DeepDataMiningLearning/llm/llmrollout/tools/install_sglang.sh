#!/usr/bin/env bash
# SGLang 0.5.23 in its own venv, without docker (an image would land on the shared system disk). The system python
# may lack ensurepip, so uv (installed into its own folder with PIP's pip) builds the venv.
#
# Two fixes the plain install needs on a machine with no system CUDA toolkit (SGLang JIT-compiles kernels at startup
# and on first use):
#  - CUDA_HOME points at the pip CUDA (servers/sglang.py sets it); the linker wants lib64/libcudart.so there.
#  - nvcc, crt, nvvm and cccl must match the CUDA 13.0 runtime headers torch brings. The resolver picks 13.4 nvcc and
#    13.3 cccl, and FlashInfer's sampling kernel then fails ("CUDA compiler and CUDA toolkit headers are incompatible").
# Then install the patch:  $SGLANG_VENV/bin/python -I sglang_patch/apply.py
#
# usage: [SGLANG_VENV=/data0/Developer/envs/sglang] [PIP=/path/to/pip] [UV_INDEX_URL=<pypi mirror>] tools/install_sglang.sh
set -euo pipefail
SGLANG_VENV=${SGLANG_VENV:-/data0/Developer/envs/sglang}
T=${UV_TOOL_DIR:-$(dirname "$SGLANG_VENV")/uvtool}
export UV_HTTP_TIMEOUT=300 UV_CACHE_DIR=${UV_CACHE_DIR:-$(dirname "$SGLANG_VENV")/../uv-cache}
[ -x "$T/bin/uv" ] || "${PIP:-pip3}" install -q --target "$T" uv
uv() { PYTHONPATH=$T "$T/bin/uv" "$@"; }
rm -rf "$SGLANG_VENV"; uv venv -p "${PYTHON:-/usr/bin/python3.12}" "$SGLANG_VENV"
for i in 1 2 3 4 5; do
  uv pip install -p "$SGLANG_VENV/bin/python" "sglang[all]==0.5.23" && break
  echo "retry $i"; sleep 10
done
uv pip install -p "$SGLANG_VENV/bin/python" "nvidia-cuda-nvcc==13.0.88" "nvidia-cuda-crt==13.0.88" \
  "nvidia-cuda-cccl==13.0.85" "nvidia-nvvm==13.0.88"
C=$("$SGLANG_VENV/bin/python" -I -c "import nvidia, os; print(os.path.join(nvidia.__path__[0], 'cu13'))")
ln -sfn lib "$C/lib64"; ln -sf libcudart.so.13 "$C/lib/libcudart.so"
"$SGLANG_VENV/bin/python" -I -c "import sglang, torch; print('INSTALL_OK', sglang.__version__, torch.__version__, torch.version.cuda)"
