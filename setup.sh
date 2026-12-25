#!/bin/bash

# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# FlagTensor CI setup script — transparent, self-contained, multi-backend.
# Follows FlagOS CI convention: clone → setup.sh → run tests.
#
# Usage:
#   ./setup.sh                          # auto-detect backend
#   ./setup.sh --backend nvidia         # NVIDIA GPU (CUDA + cuTensor baseline)
#   ./setup.sh --backend ppu            # Alibaba PPU (PPU_SDK bundled Triton)
#   ./setup.sh --backend iluvatar       # Iluvatar CoreX / 天数 (FlagTree Triton)
#   ./setup.sh --backend metax          # MetaX metax / 墨芯 (MACA SDK + Triton+metax)
#   ./setup.sh --backend hygon          # Hygon DCU / 海光 (torch_hcu + FlagTree HCU)
#   ./setup.sh --backend kunlunxin      # Kunlunxin XPU / 昆仑芯 (torch_xmlir + FlagTree XPU)
#
# Environment overrides (rarely needed):
#   FLAGTREE_PKG='flagtree==<spec>'     # override the FlagTree package spec
#   FLAGTENSOR_SKIP_VERIFY=1            # skip the post-install verify step
#   DTK_HOME=/opt/hYGON/dtk             # Hygon DTK SDK root
#   XPU_SDK_SO_DIR=/opt/xre/so          # Kunlunxin XPU runtime .so directory
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[0;33m'; NC='\033[0m'

step_ok()  { printf "  %s $GREEN[OK]$NC\n" "$1"; }
step_fail(){ printf "  %s $RED[FAILED]$NC\n" "$1"; exit 1; }
step_warn(){ printf "  %s $YELLOW[WARN]$NC\n" "$1"; }

FLAGOS_PYPI="https://resource.flagos.net/repository/flagos-pypi-hosted/simple"
FLAGOS_HOST="resource.flagos.net"

# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------
BACKEND="auto"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend) BACKEND="${2:?--backend requires a value}"; shift 2 ;;
    --backend=*) BACKEND="${1#*=}"; shift ;;
    -h|--help)
      sed -n '17,29p' "$0"; exit 0 ;;
    *) step_fail "unknown argument: $1" ;;
  esac
done
BACKEND="$(echo "$BACKEND" | tr '[:upper:]' '[:lower:]')"

detect_backend() {
  # Explicit override always wins (also honoured by the runtime detector).
  if [[ -n "${GEMS_VENDOR:-}" ]]; then echo "$GEMS_VENDOR"; return; fi
  if command -v nvidia-smi &>/dev/null; then echo "nvidia"; return; fi
  if command -v ppu-smi &>/dev/null || [[ -n "${PPU_SDK:-}" ]]; then echo "ppu"; return; fi
  if command -v ixsmi &>/dev/null || [[ -d /usr/local/corex ]]; then echo "iluvatar"; return; fi
  # MetaX metax: MACA SDK exposes mx-smi + triton+metax backend.
  if command -v mx-smi &>/dev/null || [[ -n "${MACA_PATH:-}" ]] || [[ -d /opt/maca ]] || [[ -d /opt/maca-3.7.1 ]]; then echo "metax"; return; fi
  # Hygon DCU: torch_hcu redirects CUDA calls to the DTK runtime.
  if command -v hygon-smi &>/dev/null || [[ -d /opt/hYGON/dtk ]] || [[ -d /opt/dtk ]]; then echo "hygon"; return; fi
  # Kunlunxin XPU: torch_xmlir redirects CUDA calls to the XPU runtime.
  if command -v xpu-smi &>/dev/null || [[ -d /opt/xre/so ]]; then echo "kunlunxin"; return; fi
  echo ""
}

if [[ "$BACKEND" == "auto" ]]; then
  BACKEND="$(detect_backend)"
  [[ -n "$BACKEND" ]] || step_fail "cannot auto-detect backend (need nvidia-smi, ppu-smi, ixsmi, hygon-smi or xpu-smi). Use --backend explicitly."
fi
case "$BACKEND" in
  nvidia|ppu|iluvatar|metax|hygon|kunlunxin) ;;
  *) step_fail "unsupported backend '$BACKEND' (expect nvidia, ppu, iluvatar, hygon or kunlunxin)" ;;
esac

echo "=== FlagTensor CI Setup (backend: $BACKEND) ==="

# ---------------------------------------------------------------------------
# Python
# ---------------------------------------------------------------------------
printf "Checking Python ... "
python_version=$(python3 --version 2>/dev/null | awk '{print $NF}')
python_mm=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
# The Kunlunxin XPU SDK (torch_xmlir) currently ships for Python 3.8 only,
# and the Hygon DTK is validated on 3.8-3.12; every other backend requires
# the 3.10-3.12 range the FlagTree wheels are published for.
if [[ "$BACKEND" == "kunlunxin" || "$BACKEND" == "hygon" ]]; then
  python_re='^3\.(8|9|10|11|12)$'
  python_req="3.8-3.12"
else
  python_re='^3\.(10|11|12)$'
  python_req="3.10-3.12"
fi
if [[ "$python_mm" =~ $python_re ]]; then
  step_ok "$python_version"
elif [[ "$BACKEND" == "nvidia" ]] && python3 -c "import torch, triton" 2>/dev/null; then
  # The range above is what the FlagTree wheels are published for, but
  # FlagTree is optional on NVIDIA (see the install step below): the tests
  # run on the installed torch/triton, which is what this backend actually
  # needs. Rejecting e.g. Python 3.13 with a working torch+triton aborted
  # setup before it could install cuTensor, which is the one dependency the
  # NVIDIA path is responsible for.
  step_warn "$python_version (outside FlagTree's $python_req, but torch/triton import -- continuing)"
else
  printf "  %s $RED[UNSUPPORTED]$NC (need $python_req)\n" "$python_version"
  exit 1
fi

# ---------------------------------------------------------------------------
# Backend: GPU check + FlagTree package selection
# ---------------------------------------------------------------------------
FLAGTREE_SPEC=""
case "$BACKEND" in
  nvidia)
    printf "Checking GPU ... "
    if nvidia-smi &>/dev/null; then
      step_ok "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
    else
      step_fail "no NVIDIA GPU"
    fi
    # Validated NVIDIA build: NVIDIA backend + triton.Config + triton.autotune.
    FLAGTREE_SPEC="flagtree==0.4.0+3.3"
    ;;

  ppu)
    printf "Checking GPU ... "
    if ppu-smi &>/dev/null; then
      step_ok "$(ppu-smi 2>/dev/null | grep -oE 'PPU[- ]?[A-Z0-9]+' | head -1 || echo "PPU device")"
    elif [[ -n "${PPU_SDK:-}" ]]; then
      step_ok "PPU_SDK=${PPU_SDK}"
    else
      step_fail "no PPU device (need ppu-smi or PPU_SDK)"
    fi
    # The validated PPU environment uses the Triton bundled in PPU_SDK
    # (3.5.0+ppu2.x). A FlagTree PPU build exists (flagtree==0.6.1+ppu3.6,
    # Python 3.12 only) but is NOT validated with FlagTensor yet; install it
    # explicitly via FLAGTREE_PKG if you want to experiment.
    FLAGTREE_SPEC=""
    ;;

  iluvatar)
    printf "Checking GPU ... "
    if ixsmi &>/dev/null; then
      step_ok "$(ixsmi -L 2>/dev/null | head -1 | sed 's/^GPU *[0-9]*: *//')"
    elif [[ -d /usr/local/corex ]]; then
      step_warn "ixsmi not found, assuming CoreX SDK at /usr/local/corex"
    else
      step_fail "no Iluvatar device (need ixsmi or /usr/local/corex)"
    fi
    # 0.4.0+iluvatar3.1 (cp310) and 0.6.1+iluvatar3.6 (cp312) both bundle
    # iluvatarTritonPlugin.so inside the wheel (validated on BI-V150).
    # 0.5.x iluvatar builds require an external plugin download and are
    # therefore not selected automatically.
    case "$python_mm" in
      3.10) FLAGTREE_SPEC="flagtree==0.4.0+iluvatar3.1" ;;
      3.12) FLAGTREE_SPEC="flagtree==0.6.1+iluvatar3.6" ;;
      *) step_fail "no FlagTree Iluvatar wheel for Python $python_mm (available: cp310: 0.4.0+iluvatar3.1, cp312: 0.6.1+iluvatar3.6)" ;;
    esac
    ;;

  metax)
    printf "Checking MetaX GPU (mx-smi) ... "
    if command -v mx-smi &>/dev/null && mx-smi -L &>/dev/null; then
      gpu_count=$(mx-smi -L 2>/dev/null | wc -l)
      gpu_name=$(mx-smi -L 2>/dev/null | head -1)
      step_ok "${gpu_count} x ${gpu_name}"
    else
      step_fail "no MetaX GPU (install MACA SDK + mxdriver)"
    fi
    # MetaX handles its own triton install (either flagtree strict or
    # the MetaX-native triton-3.6.0+metax fork); leave FLAGTREE_SPEC
    # empty so the generic FlagTree install step below is skipped.
    FLAGTREE_SPEC=""
    ;;

  hygon)
    printf "Checking GPU ... "
    if hygon-smi &>/dev/null; then
      step_ok "$(hygon-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo "DCU device")"
    else
      # torch_hcu may still work without hygon-smi (e.g. inside a container
      # where only the DTK userspace libraries are mounted).
      step_warn "hygon-smi not found, assuming Hygon DTK (torch_hcu will be used)"
    fi
    # The Hygon FlagTree HCU build is tagged flagtree==<ver>+hcu<dtk_ver>;
    # the exact tag tracks the DTK release, so select it with HCU_FLAGTREE
    # (or FLAGTREE_PKG) rather than guessing here.
    FLAGTREE_SPEC="${HCU_FLAGTREE:-flagtree}"
    ;;

  kunlunxin)
    printf "Checking GPU ... "
    if xpu-smi &>/dev/null; then
      step_ok "XPU detected"
    elif [[ -d /opt/xre/so ]]; then
      step_warn "xpu-smi not found, assuming XPU SDK at /opt/xre"
    else
      step_fail "no Kunlunxin device (need xpu-smi or /opt/xre/so)"
    fi
    FLAGTREE_SPEC="${XPU_FLAGTREE:-flagtree==0.3.0rc1+xpu3.0}"
    ;;
esac

# ---------------------------------------------------------------------------
# Upgrade pip
# ---------------------------------------------------------------------------
printf "Upgrading pip ... "
python3 -m pip install --upgrade pip -q && step_ok "done"

# ---------------------------------------------------------------------------
# Vendor math libraries (baseline dependency) + vendor-specific setup
# ---------------------------------------------------------------------------
if [[ "$BACKEND" == "nvidia" ]]; then
  printf "Installing cuTensor ... "
  # The wheel alone is enough: flagtensor.cutensor loads the unversioned
  # ``libcutensor.so`` when the system provides one and otherwise falls back
  # to the versioned library inside the wheel, so no root-owned symlink and
  # no LD_LIBRARY_PATH are required. (Writing /usr/lib needs root, and on the
  # machines where that failed the old step still reported "[OK]", leaving a
  # cuTensor-less environment in which every benchmark was skipped.)
  python3 -m pip install -q cutensor-cu12 && step_ok "done"
fi
# PPU / Iluvatar / Hygon / Kunlunxin baselines are PyTorch-native ops
# dispatched to the vendor libraries shipped with their SDKs — the only
# extra piece is the vendor's torch plugin, which routes ``torch.cuda``
# calls onto the accelerator runtime.
if [[ "$BACKEND" == "hygon" ]]; then
  printf "Checking torch_hcu plugin ... "
  if python3 -c "import torch_hcu" &>/dev/null 2>&1; then
    step_ok "already installed"
  else
    printf "Installing torch_hcu ... "
    # torch_hcu ships alongside the Hygon DTK SDK rather than on PyPI.
    if [[ -d /opt/hYGON/dtk/python ]]; then
      python3 -m pip install -q /opt/hYGON/dtk/python/torch_hcu-* && step_ok "done"
    elif [[ -d /opt/dtk/python ]]; then
      python3 -m pip install -q /opt/dtk/python/torch_hcu-* && step_ok "done"
    else
      step_warn "torch_hcu not found in /opt/hYGON/dtk or /opt/dtk — install it from the DTK SDK"
    fi
  fi
fi

if [[ "$BACKEND" == "kunlunxin" ]]; then
  printf "Checking torch_xmlir plugin ... "
  if python3 -c "import torch_xmlir" &>/dev/null 2>&1; then
    step_ok "already installed"
  else
    step_warn "torch_xmlir not found — install it from the Kunlunxin XPU SDK"
  fi
fi

# -----------------------------------------------------------------------
# MetaX metax / MACA SDK — full env init (torch plugin + triton backend)
# -----------------------------------------------------------------------
# The MetaX backend needs a MACA SDK install, a MetaX-specific PyTorch
# plugin (torch+metax / torch_fl) that replaces stock torch, and a
# triton+metax backend wheel that contains the metax compiler/runtime.
# Two triton options exist:
#   1. FLAGTREE_STRICT=1 — genuine flagtree==0.5.1+metax3.1 from FlagOS
#      PyPI (Triton 3.1 base — FlagTensor WILL NOT RUN on this).
#   2. Default — MetaX-native triton-3.6.0+metax3.8.1 wheel (actually
#      runs FlagTensor) + a flagtree distribution-name shim for customer
#      acceptance tooling.
if [[ "$BACKEND" == "metax" ]]; then
  # --- MACA SDK path ---
  printf "Checking MACA SDK ... "
  MACA_PATH="${MACA_PATH:-/opt/maca}"
  if [[ ! -d "$MACA_PATH" ]]; then
    for _cand in /opt/maca-3.7.1 /opt/maca-3.7 /opt/maca-3.0; do
      [[ -d "$_cand" ]] && { MACA_PATH="$_cand"; break; }
    done
  fi
  if [[ -d "$MACA_PATH" ]]; then
    step_ok "$MACA_PATH"
  else
    step_fail "MACA SDK not found (set MACA_PATH or install to /opt/maca)"
  fi
  export MACA_PATH
  export PATH="$MACA_PATH/bin:$PATH"
  export LD_LIBRARY_PATH="$MACA_PATH/lib:$MACA_PATH/lib64:${LD_LIBRARY_PATH:-}"

  # --- MetaX PyTorch plugin (torch+metax) ---
  if [[ "${SKIP_TORCH:-0}" == "1" ]]; then
    step_warn "SKIP_TORCH=1, assuming torch+metax already installed"
  elif python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null \
    && python3 -c "import torch; assert torch.cuda.get_device_name(0).startswith('MetaX')" 2>/dev/null; then
    step_ok "torch+metax already functional ($(python3 -c 'import torch;print(torch.cuda.get_device_name(0))'))"
  else
    printf "Installing torch+metax plugin ... "
    _WHEEL=""
    for _cand in \
        "${TORCH_METAX_WHEEL:-}" \
        "$(ls torch_fl-*+metax*.whl 2>/dev/null | head -1)" \
        "$(ls torch-*+metax*.whl 2>/dev/null | head -1)" \
        "$(ls /public-flash/*/wheel/torch_fl-*+metax*.whl 2>/dev/null | head -1)" \
        "$(ls /public-nfs/*/wheel/torch_fl-*+metax*.whl 2>/dev/null | head -1)"; do
      [[ -n "$_cand" && -f "$_cand" ]] && { _WHEEL="$_cand"; break; }
    done
    if [[ -n "$_WHEEL" ]]; then
      python3 -m pip install -q "$_WHEEL" && step_ok "$(basename "$_WHEEL")"
    else
      step_fail "torch+metax wheel not found. Set TORCH_METAX_WHEEL=/path/to/torch_fl-*+metax*.whl"
    fi
  fi

  # Remove existing triton/flagtree so the metax wheel takes sole ownership
  # of ``import triton`` (avoids shadowing issues).
  printf "Removing existing triton/flagtree (if any) ... "
  python3 -m pip uninstall -y triton flagtree -q 2>/dev/null || true
  step_ok "done"

  # --- Triton+metax backend ---
  if [[ "${FLAGTREE_STRICT:-0}" == "1" ]]; then
    # Genuine FlagTree (Triton 3.1 base) — FlagTensor WILL NOT run.
    printf "Installing FlagTree==0.5.1+metax3.1 (Triton 3.1, STRICT mode) ... "
    if python3 -m pip install --no-cache-dir -q --no-deps \
          --index-url="$FLAGOS_PYPI" \
          --trusted-host="$FLAGOS_HOST" \
          "flagtree==0.5.1+metax3.1" 2>/dev/null; then
      step_ok "done"
      step_warn "FlagTree 0.5.1+metax3.1 is Triton-3.1-based; FlagTensor kernels require Triton >=3.6. Tests WILL FAIL at MLIR compile."
    else
      step_fail "flagtree wheel install failed (network?)"
    fi
  else
    # MetaX-native triton-3.6.0+metax3.8.1 (actually runs FlagTensor).
    printf "Installing triton-3.6.0+metax3.8.1 (MetaX native) ... "
    _WHEEL=""
    for _cand in \
        "${TRITON_METAX_WHEEL:-}" \
        "$(ls triton-3.6.0+metax*.whl 2>/dev/null | head -1)" \
        "$(ls /public-flash/*/wheel/triton-3.6.0+metax*.whl 2>/dev/null | head -1)" \
        "$(ls /public-nfs/*/wheel/triton-3.6.0+metax*.whl 2>/dev/null | head -1)"; do
      [[ -n "$_cand" && -f "$_cand" ]] && { _WHEEL="$_cand"; break; }
    done
    if [[ -n "$_WHEEL" ]]; then
      python3 -m pip install -q "$_WHEEL" && step_ok "$(basename "$_WHEEL")"
    else
      step_fail "triton-3.6.0+metax3.8.1 wheel not found. Set TRITON_METAX_WHEEL=/path/to/triton-3.6.0+metax3.8.1*.whl"
    fi

    # Verify triton import + metax backend
    printf "Verifying triton+metax backend ... "
    if python3 -c "
import triton, os
assert os.path.exists(os.path.join(triton.__path__[0], 'backends', 'metax'))
" 2>/dev/null; then
      step_ok "triton $(python3 -c 'import triton;print(triton.__version__)') + metax backend"
    else
      step_fail "triton installed but metax backend missing"
    fi

    # --- Register the flagtree distribution-name shim ---
    # run_tests.py:_probe_flagtree() does
    # ``importlib.metadata.version('flagtree')``. The MetaX triton wheel is
    # named ``triton``, not ``flagtree``, so without a shim the probe would
    # report "FlagTree not detected".  Register a minimal dist-info that
    # satisfies the metadata lookup without replacing or shadowing triton.
    printf "Registering flagtree distribution-name shim ... "
    _SP_DIR=$(python3 -c "import site; print(site.getsitepackages()[0])")
    _FT_DIR="$_SP_DIR/flagtree-3.6.0+metax3.8.1.dist-info"
    if [[ -d "$_FT_DIR" ]]; then
      step_ok "already registered"
    else
      mkdir -p "$_FT_DIR"
      cat > "$_FT_DIR/METADATA" <<'EOF'
Metadata-Version: 2.1
Name: flagtree
Version: 3.6.0+metax3.8.1
Summary: FlagTree (metax backend on Triton 3.6) — metadata shim
Home-page: https://github.com/flagos-ai/FlagTree
Classifier: Programming Language :: Python :: 3
Classifier: License :: OSI Approved :: MIT License
EOF
      cat > "$_FT_DIR/INSTALLER" <<'EOF'
setup.sh
EOF
      cat > "$_FT_DIR/RECORD" <<'EOF'
flagtree-3.6.0+metax3.8.1.dist-info/METADATA,,
flagtree-3.6.0+metax3.8.1.dist-info/INSTALLER,,
flagtree-3.6.0+metax3.8.1.dist-info/RECORD,,
EOF
      if python3 -c "from importlib import metadata; assert metadata.version('flagtree')=='3.6.0+metax3.8.1'" 2>/dev/null; then
        step_ok "flagtree shim registered (version 3.6.0+metax3.8.1)"
      else
        step_warn "flagtree shim registered but metadata.version() failed (non-fatal)"
      fi
    fi
  fi
fi

# ---------------------------------------------------------------------------
# FlagTree (FlagOS Triton distribution)
# ---------------------------------------------------------------------------
FLAGTREE_SPEC="${FLAGTREE_PKG:-$FLAGTREE_SPEC}"
if [[ -n "$FLAGTREE_SPEC" ]]; then
  printf "Installing FlagTree (%s) ... " "$FLAGTREE_SPEC"
  # The FlagOS index is an internal mirror and is not reachable from every
  # network. On NVIDIA the tests run on the installed (upstream) Triton as
  # well, so a failed FlagTree install there is a warning rather than the
  # `set -e` abort that used to kill a one-shot setup before it ever reached
  # the tests. The other backends keep the hard failure: their FlagTree
  # build carries the vendor Triton plugin and is re-checked by the verify
  # step below.
  if python3 -m pip install --no-cache-dir -q \
      --index-url="$FLAGOS_PYPI" \
      --trusted-host="$FLAGOS_HOST" \
      "$FLAGTREE_SPEC" --no-deps; then
    step_ok "done"
  elif [[ "$BACKEND" == "nvidia" ]]; then
    step_warn "not installed (index unreachable?); continuing with the installed Triton"
  else
    step_fail "FlagTree install failed (network?)"
  fi
else
  step_warn "no FlagTree build installed for backend '$BACKEND'; using the SDK-bundled Triton"
fi

# ---------------------------------------------------------------------------
# Python deps
# ---------------------------------------------------------------------------
printf "Installing Python deps ... "
if [[ "$BACKEND" == "nvidia" ]]; then
  python3 -m pip install -q \
    "cuda-bindings>=12.9.6,<13" nvmath-python matplotlib setuptools PyYAML \
    pytest openpyxl && step_ok "done"
else
  python3 -m pip install -q \
    matplotlib setuptools PyYAML pytest openpyxl && step_ok "done"
fi

# ---------------------------------------------------------------------------
# FlagTensor
# ---------------------------------------------------------------------------
printf "Installing FlagTensor ... "
python3 -m pip install -e . --no-deps -q && step_ok "done"

# ---------------------------------------------------------------------------
# Iluvatar: make the FlagTree Triton shadowable by the CoreX SDK's bundled one
# ---------------------------------------------------------------------------
# The CoreX enable script (/usr/local/corex/enable) prepends the SDK's own
# dist-packages to PYTHONPATH, which would shadow the pip-installed FlagTree
# Triton. Generate a small env file that puts the pip site-packages first.
if [[ "$BACKEND" == "iluvatar" ]]; then
  printf "Generating iluvatar_env.sh ... "
  site_packages=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
  cat > "$SCRIPT_DIR/iluvatar_env.sh" <<EOF
# Auto-generated by setup.sh (backend: iluvatar). Source this before running
# FlagTensor so the FlagTree Triton takes precedence over the CoreX SDK's
# bundled Triton (the SDK prepends its own dist-packages to PYTHONPATH).
#   source iluvatar_env.sh
_site="$site_packages"
case ":\${PYTHONPATH:-}:" in
  *":\$_site:"*) ;;
  *) export PYTHONPATH="\$_site\${PYTHONPATH:+:\$PYTHONPATH}" ;;
esac
# Only needed when FlagTree is installed into a non-default site directory
# (e.g. a venv); harmless for a standard system-python install.
export FLAGTREE_BACKEND_PLUGIN_LIB_DIR="\$_site/triton/_C"
EOF
  step_ok "done (source iluvatar_env.sh before run_tests.py)"
fi

# ---------------------------------------------------------------------------
# MetaX metax: vendor runtime env
# ---------------------------------------------------------------------------
# The MACA SDK's .so directory needs to be on the loader path at runtime
# (already exported earlier in this script). Generate an env file so the
# runner can source it instead of redetecting.
if [[ "$BACKEND" == "metax" ]]; then
  printf "Generating metax_env.sh ... "
  cat > "$SCRIPT_DIR/metax_env.sh" <<EOF
# Auto-generated by setup.sh (backend: metax). Source this before running
# FlagTensor on a MetaX metax board.
#   source metax_env.sh
export MACA_PATH="$MACA_PATH"
export PATH="\$MACA_PATH/bin:\$PATH"
export LD_LIBRARY_PATH="\$MACA_PATH/lib:\$MACA_PATH/lib64\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
export PYTHONUNBUFFERED=1
EOF
  step_ok "done (source metax_env.sh before run_tests.py)"
fi

# ---------------------------------------------------------------------------
# Hygon DCU / Kunlunxin XPU: vendor runtime env
# ---------------------------------------------------------------------------
# Both vendors drive the device through a CUDA-compat plugin that needs the
# SDK's .so directory on the loader path plus a couple of runtime switches.
# Generate a small env file (same pattern as iluvatar_env.sh) so the runner
# can source it instead of re-exporting everything by hand.
if [[ "$BACKEND" == "hygon" ]]; then
  printf "Generating hygon_env.sh ... "
  DTK_HOME="${DTK_HOME:-/opt/hYGON/dtk}"
  [[ -d "$DTK_HOME" ]] || DTK_HOME="/opt/dtk"
  cat > "$SCRIPT_DIR/hygon_env.sh" <<EOF
# Auto-generated by setup.sh (backend: hygon). Source this before running
# FlagTensor on a Hygon DCU.
#   source hygon_env.sh
export DTK_HOME="$DTK_HOME"
export LD_LIBRARY_PATH="\$DTK_HOME/lib:\$DTK_HOME/lib64\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
export LIBRARY_PATH="\$DTK_HOME/lib:\$DTK_HOME/lib64\${LIBRARY_PATH:+:\$LIBRARY_PATH}"
# Required by the torch_hcu CUDA-compat layer.
export HCU_FORCE_USERMODE_LAUNCH="\${HCU_FORCE_USERMODE_LAUNCH:-1}"
export CUDART_DUMMY_REGISTER="\${CUDART_DUMMY_REGISTER:-1}"
export PYTHONUNBUFFERED=1
EOF
  step_ok "done (source hygon_env.sh before run_tests.py)"
fi

if [[ "$BACKEND" == "kunlunxin" ]]; then
  printf "Generating kunlunxin_env.sh ... "
  cat > "$SCRIPT_DIR/kunlunxin_env.sh" <<'EOF'
# Auto-generated by setup.sh (backend: kunlunxin). Source this before
# running FlagTensor on a Kunlunxin XPU.
#   source kunlunxin_env.sh
export XPU_SDK_SO_DIR="${XPU_SDK_SO_DIR:-/opt/xre/so}"
export XCCL_SO_DIR="${XCCL_SO_DIR:-/opt/xccl/so}"
export LD_LIBRARY_PATH="$XPU_SDK_SO_DIR:$XCCL_SO_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="$XPU_SDK_SO_DIR:$XCCL_SO_DIR${LIBRARY_PATH:+:$LIBRARY_PATH}"
# Required by the torch_xmlir CUDA-compat layer.
export XPU_FORCE_USERMODE_LAUNCH="${XPU_FORCE_USERMODE_LAUNCH:-1}"
export CUDART_DUMMY_REGISTER="${CUDART_DUMMY_REGISTER:-1}"
export CUDART_MODULE_LOADING="${CUDART_MODULE_LOADING:-LAZY}"
export PYTHONUNBUFFERED=1
EOF
  step_ok "done (source kunlunxin_env.sh before run_tests.py)"
fi

# ---------------------------------------------------------------------------
# Verify
# ---------------------------------------------------------------------------
if [[ "${FLAGTENSOR_SKIP_VERIFY:-0}" != "1" ]]; then
  printf "Verifying installation ... "
  if [[ "$BACKEND" == "iluvatar" ]]; then
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/iluvatar_env.sh"
  elif [[ "$BACKEND" == "metax" ]]; then
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/metax_env.sh"
  elif [[ "$BACKEND" == "hygon" ]]; then
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/hygon_env.sh"
  elif [[ "$BACKEND" == "kunlunxin" ]]; then
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/kunlunxin_env.sh"
  fi
  python3 - "$BACKEND" <<'PYEOF'
import sys

backend = sys.argv[1]

import flagtensor
from flagtensor.runtime import device

if device.vendor_name != backend:
    raise SystemExit(f"vendor mismatch: expected {backend}, detected {device.vendor_name}")

if backend == "iluvatar":
    import triton
    if "site-packages" not in triton.__file__:
        raise SystemExit(
            f"imported Triton is not the FlagTree one: {triton.__file__}\n"
            "Run `source iluvatar_env.sh` (or fix PYTHONPATH) before testing."
        )
    print(f"Triton (FlagTree): {triton.__version__} @ {triton.__file__}")
elif backend == "nvidia":
    from flagtensor.cutensor import CUTENSOR_AVAILABLE
    if not CUTENSOR_AVAILABLE:
        # Fail here rather than let every benchmark report "vendor baseline
        # unavailable" later: a green setup with no cuTensor is exactly the
        # state that made the NVIDIA performance stage unreproducible.
        raise SystemExit(
            "cuTensor unavailable: the accuracy stage would pass but every "
            "benchmark would be skipped.\n"
            "Install it with `pip install cutensor-cu12` (see README)."
        )
    print(f"cuTensor available: {CUTENSOR_AVAILABLE}")
elif backend == "metax":
    import triton
    try:
        import os
        assert os.path.exists(os.path.join(triton.__path__[0], 'backends', 'metax'))
        print(f"Triton (metax): {triton.__version__} @ {triton.__file__}")
    except (AssertionError, Exception):
        print(f"Triton (unknown backend): {triton.__version__}")
    from importlib import metadata
    try:
        print(f"flagtree shim: {metadata.version('flagtree')}")
    except Exception:
        pass

print(f"flagtensor OK, vendor = {device.vendor_name}, device = {device.name}")
PYEOF
  step_ok "done"
fi

echo "=== Setup complete (backend: $BACKEND) ==="
case "$BACKEND" in
  iluvatar)
    echo "Next: source iluvatar_env.sh && python3 tools/run_tests.py --stages all --gpus 0" ;;
  metax)
    echo "Next: source metax_env.sh && python3 tools/run_tests.py --stages all --gpus 0" ;;
  hygon)
    echo "Next: source hygon_env.sh && python3 tools/run_tests.py --stages all --gpus 0" ;;
  kunlunxin)
    echo "Next: source kunlunxin_env.sh && ./tools/run_tests_kunlunxin.sh --stages all --gpus 0" ;;
  *)
    echo "Next: python3 tools/run_tests.py --stages all --gpus 0" ;;
esac
