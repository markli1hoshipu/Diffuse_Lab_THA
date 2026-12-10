# syntax=docker/dockerfile:1
# ---- RoboDyna simulator base (shared by every task image; generated into each Dockerfile) ----
# RoboDyna (RoboTwin 2.0 based: SAPIEN 3 path-traced rendering + CuRobo IK), pinned to a public
# commit, plus a separate Python for running controllers. Builds on x86_64 (CUDA 12.8, needs an
# NVIDIA driver >= 525 with the Vulkan ICD exposed to containers) and aarch64 (CUDA 13, GB10).
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS cuda-amd64
FROM nvidia/cuda:13.0.1-devel-ubuntu24.04 AS cuda-arm64
FROM cuda-${TARGETARCH}
ARG TARGETARCH

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_DRIVER_CAPABILITIES=all \
    VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    PYTHONWARNINGS=ignore::UserWarning

RUN apt-get update && apt-get install -y --no-install-recommends \
      git curl ca-certificates build-essential ninja-build unzip ffmpeg \
      libvulkan1 vulkan-tools libxext6 libx11-6 libglvnd0 libegl1 libgl1 \
      libglib2.0-0 libsm6 libxrender1 libgomp1 libusb-1.0-0 python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*

# Simulator Python: 3.10 (SAPIEN's aarch64 wheel is cp310 only)
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /usr/local/bin/
RUN uv python install 3.10 && uv venv --python 3.10 /opt/venv
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH

RUN case "$TARGETARCH" in arm64) CU=cu130 ;; *) CU=cu128 ;; esac \
 && uv pip install 'torch==2.9.1' --index-url "https://download.pytorch.org/whl/$CU" \
 && uv pip install 'numpy<2' ninja

# SAPIEN 3.0.3 (aarch64 wheel from the GitHub release), glibc 2.39 librt fix, utf-8 URDF loader
RUN if [ "$TARGETARCH" = arm64 ]; then \
      curl -fsSL -o /tmp/sapien-3.0.3-cp310-cp310-linux_aarch64.whl \
        https://github.com/haosulab/SAPIEN/releases/download/3.0.3/sapien-3.0.3-cp310-cp310-linux_aarch64.whl \
      && uv pip install /tmp/sapien-3.0.3-cp310-cp310-linux_aarch64.whl && rm /tmp/sapien-*.whl; \
    else uv pip install 'sapien==3.0.3'; fi \
 && SL="$(python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")/sapien.libs" \
 && for V in $(ls "$SL" 2>/dev/null | grep -E '^librt-[0-9].*\.so$'); do ln -sf "/lib/$(uname -m)-linux-gnu/librt.so.1" "$SL/$V"; done \
 && F="$(python -c 'import sapien,pathlib;print(pathlib.Path(sapien.__file__).resolve().parent)')/wrapper/urdf_loader.py" \
 && sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' "$F"

RUN uv pip install 'transforms3d==0.4.2' 'gymnasium==0.29.1' 'open3d==0.18.0' imageio-ffmpeg h5py \
      termcolor av matplotlib 'pyglet<2' toppra pydantic 'huggingface_hub==0.25.0' zarr scipy \
      'trimesh==4.4.3' imageio Pillow PyYAML openai moviepy wandb \
      setuptools setuptools_scm tomli wheel 'warp-lang==1.12.1'

# open3d must load before sapien on aarch64 (clashing bundled libs), else the renderer segfaults
RUN printf 'try:\n    import open3d  # noqa: F401\nexcept Exception:\n    pass\n' \
      > "$(python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")/sitecustomize.py"

# RoboDyna (public, Apache-2.0) at a fixed commit, and its asset package (~1.2 GiB)
ARG ROBODYNA_COMMIT=066e11e01e983ffa9238ee295e6d50935d321b12
RUN git clone https://github.com/RoboDyna/robodyna.git /opt/robodyna && cd /opt/robodyna \
 && git checkout "$ROBODYNA_COMMIT" && git rev-parse HEAD > /opt/robodyna/.robodyna_commit
WORKDIR /opt/robodyna

# CuRobo v0.7.7 from source with the clear_cache patch
ENV CUDA_HOME=/usr/local/cuda FORCE_CUDA=1 MAX_JOBS=16
RUN git clone --depth 1 --branch v0.7.7 https://github.com/NVlabs/curobo.git envs/curobo \
 && python - envs/curobo/src/curobo/geom/sdf/world_mesh.py <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
old = '        if self._env_mesh_names is not None:\n            self._env_mesh_names = [\n                [None for _ in range(self.cache["mesh"])] for _ in range(self.n_envs)\n            ]'
new = '        if self._env_mesh_names is not None:\n            for i in range(len(self._env_mesh_names)):\n                for j in range(len(self._env_mesh_names[i])):\n                    self._env_mesh_names[i][j] = None'
assert old in s, "curobo clear_cache patch target not found"
open(p, 'w').write(s.replace(old, new))
PY
RUN case "$TARGETARCH" in arm64) export TORCH_CUDA_ARCH_LIST="12.0" ;; \
      *) export TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;12.0" ;; esac \
 && uv pip install scikit-build-core cmake pybind11 \
 && uv pip install --no-build-isolation -e envs/curobo

RUN python assets/_download.py && python script/update_embodiment_config_path.py < /dev/null

# envs/_base_task.py does `from scene_utils import print_c`; scene_utils.py lives in
# script/bench_script, which the public repo does not put on the path.
ENV PYTHONPATH=/opt/robodyna:/opt/robodyna/script/bench_script

# Controller runtime: the system Python 3.12 with numpy / scipy / OpenCV only, no simulator
# packages, run as the unprivileged `policy` user.
RUN /usr/bin/python3 -m venv /opt/policy-venv \
 && /opt/policy-venv/bin/pip install --no-cache-dir 'numpy==2.5.5' 'scipy==1.18.1' 'opencv-python-headless==5.1.0.95' \
 && useradd --system --no-create-home --shell /usr/sbin/nologin policy

# Vulkan driver manifest. NVIDIA Container Toolkit 1.20 mounts the host's manifest here, but some
# older versions (1.17 on part of our cluster) mount only the driver libraries, and SAPIEN then
# finds no rendering device. This copy points at the library every version mounts; a mounted
# manifest replaces it.
RUN mkdir -p /etc/vulkan/icd.d \
 && echo '{"file_format_version": "1.0.1", "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.3.0"}}' \
      > /etc/vulkan/icd.d/nvidia_icd.json
# ---- end of base ----

# ---- task image: agent workspace ----
# The agent works as the unprivileged user `agent` (task.toml [agent] user) and sees the station
# as a black box, the way an engineer sees a real cell: the simulator, its Python and the harness
# are root-only. `rd-eval` runs episodes as root through sudo, reads and writes files as the
# calling user, and shows only what a controller sees and each episode's outcome. Controllers run
# as the user `policy`, as in the verifier.
RUN apt-get update && apt-get install -y --no-install-recommends sudo \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --shell /bin/bash agent
COPY harness/ /opt/harness/
COPY controller/ /workspace/controller/
RUN env | grep -v -E '^(HOME|HOSTNAME|PWD|OLDPWD|SHLVL|TERM|_)=' > /etc/rd-eval.env \
 && chmod 600 /etc/rd-eval.env \
 && install -m 755 /opt/harness/rd-eval /usr/local/bin/rd-eval \
 && install -m 755 /opt/harness/rd-eval-root /usr/local/sbin/rd-eval-root \
 && echo 'agent ALL=(root) NOPASSWD: /usr/local/sbin/rd-eval-root' > /etc/sudoers.d/rd-eval \
 && chmod 440 /etc/sudoers.d/rd-eval \
 && chmod 700 /opt/robodyna /opt/harness /opt/venv \
 && chown -R agent:agent /workspace \
 && ln -s /opt/policy-venv/bin/python /usr/local/bin/python \
 && ln -s /opt/policy-venv/bin/python /usr/local/bin/python3
# /opt/venv/bin leads PATH but is closed to `agent`, so for that user `python` is the controller's
# interpreter above (numpy, scipy, OpenCV). Root still finds /opt/venv/bin/python first.
WORKDIR /workspace
