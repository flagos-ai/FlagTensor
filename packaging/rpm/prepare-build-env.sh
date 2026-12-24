#!/bin/bash
set -euo pipefail

configure_flagos_repo() {
    local etc_root suite key_url expected_fpr repo_url colons pub_count got_fpr
    etc_root="${FLAGOS_ETC_ROOT:-}"
    suite="$(cat "${etc_root}/etc/flagos-yum-suite")"
    key_url="${FLAGOS_YUM_KEY:-https://resource.flagos.net/repository/apt-keys/pub/flagos-yum-public-key.asc}"
    expected_fpr="${FLAGOS_YUM_KEY_FPR:-BAC59D4CD29DC04EBC87DB976F459D549AF10EA3}"
    repo_url="${FLAGOS_YUM:-https://resource.flagos.net/repository/flagos-yum-${suite}}"

    install -d -m 0755 "${etc_root}/etc/pki/rpm-gpg" "${etc_root}/etc/yum.repos.d"
    tmp_gpg="$(mktemp -d)"
    trap 'rm -rf -- "${tmp_gpg:-}"' EXIT
    chmod 0700 "${tmp_gpg}"
    curl -fsSL "${key_url}" -o "${tmp_gpg}/key.asc"
    colons="$(GNUPGHOME="${tmp_gpg}" gpg --batch --show-keys --with-colons "${tmp_gpg}/key.asc" 2>/dev/null)"
    pub_count="$(printf '%s\n' "${colons}" | grep -c '^pub:' || true)"
    if [ "${pub_count}" -ne 1 ]; then
        rm -rf "${tmp_gpg}"
        echo "Expected 1 primary key in ${key_url}, found ${pub_count}" >&2
        exit 1
    fi
    got_fpr="$(printf '%s\n' "${colons}" | grep '^fpr:' | head -n 1 | cut -d: -f10)"
    if [ "${got_fpr}" != "${expected_fpr}" ]; then
        rm -rf "${tmp_gpg}"
        echo "Unexpected FlagOS YUM key fingerprint: ${got_fpr}" >&2
        exit 1
    fi
    install -m 0644 "${tmp_gpg}/key.asc" "${etc_root}/etc/pki/rpm-gpg/RPM-GPG-KEY-flagos"
    rm -rf "${tmp_gpg}"
    if command -v rpmkeys >/dev/null 2>&1; then
        rpmkeys ${FLAGOS_RPMDB:+--dbpath "${FLAGOS_RPMDB}"} --import "${etc_root}/etc/pki/rpm-gpg/RPM-GPG-KEY-flagos"
    else
        rpm ${FLAGOS_RPMDB:+--dbpath "${FLAGOS_RPMDB}"} --import "${etc_root}/etc/pki/rpm-gpg/RPM-GPG-KEY-flagos"
    fi
    printf '[flagos]\nname=FlagOS\nbaseurl=%s\nenabled=1\ngpgcheck=1\ngpgkey=file://%s/etc/pki/rpm-gpg/RPM-GPG-KEY-flagos\n' \
        "${repo_url}" "${etc_root}" > "${etc_root}/etc/yum.repos.d/flagos.repo"
}

if [ "${1:-}" = "--configure-repo" ]; then
    configure_flagos_repo
    exit 0
fi

# Match libtriton-jit's Python and torch versions, with CUDA-enabled torch
# because FlagTensor includes ATen/cuda and c10/cuda headers.
. /etc/os-release
json_package=json-devel
torch_index=()
case "${ID}" in
    rocky|rhel|almalinux|centos)
        dnf install -y epel-release dnf-plugins-core
        dnf config-manager --set-enabled crb 2>/dev/null || \
            dnf config-manager --set-enabled powertools
        python_packages='torch==2.8.0 triton==3.4.0 pybind11==3.1.0'
        suite=rhel9
        ;;
    openEuler)
        json_package=nlohmann-json-devel
        python_packages='torch==2.8.0+cu128 triton==3.4.0 pybind11==3.1.0'
        torch_index=(--extra-index-url https://download.pytorch.org/whl/cu128)
        suite=openeuler24.03
        printf '%%dist .oe%s\n' "${VERSION_ID//./}" > /etc/rpm/macros.flagtensor-dist
        ;;
    fedora)
        # Fedora 43's Python 3.14 needs the newer libtriton-jit stack.
        python_packages='torch==2.9.0+cu128 triton==3.5.0 pybind11==3.1.0'
        torch_index=(--extra-index-url https://download.pytorch.org/whl/cu128)
        suite=fedora43
        curl -fsSL -o /etc/yum.repos.d/cuda-fedora43.repo \
            https://developer.download.nvidia.com/compute/cuda/repos/fedora43/x86_64/cuda-fedora43.repo
        dnf install -y cuda-nvcc-13-2 cuda-cudart-devel-13-2 \
            cuda-driver-devel-13-2 cuda-cccl-13-2 cuda-nvrtc-devel-13-2
        ;;
    *)
        echo "Unsupported RPM build distribution: ${ID}" >&2
        exit 1
        ;;
esac

dnf install -y --allowerasing ca-certificates cmake curl fmt-devel gcc-c++ \
    git gnupg2 "${json_package}" ninja-build patchelf python3-devel \
    python3-pip python3-packaging python3-setuptools python3-wheel rpm-build \
    rpmdevtools findutils tar gzip
dnf clean all
read -r -a packages <<< "${python_packages}"
python3 -m pip install --no-cache-dir "${torch_index[@]}" "${packages[@]}" build 'setuptools>=64' wheel

# Defer FlagOS YUM repo configuration until local-deps/ is found empty so
# pre-publication builds do not query uninitialized remote repodata.
printf '%s\n' "${suite}" > /etc/flagos-yum-suite
