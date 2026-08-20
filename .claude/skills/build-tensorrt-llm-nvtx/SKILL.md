# Build TensorRT-LLM with NVTX Support

Build TensorRT-LLM from source with NVTX profiling support enabled.

## Prerequisites

- Docker installed with NVIDIA GPU support
- Git repository already cloned

## Build Steps

### 1. Apply libnuma Fix

The build requires libnuma, but systems may only have the versioned library (libnuma.so.1) instead of the development symlink (libnuma.so). Apply this fix first:

Edit `cpp/libnuma_conan.py` and add versioned library support to the library candidates list:

```python
# Around line 28-38, modify to include .so.1 versions:
if arch == "x86_64":
    lib_candidates.append("/usr/lib/x86_64-linux-gnu/libnuma.so")
    lib_candidates.append("/usr/lib/x86_64-linux-gnu/libnuma.so.1")  # Add this
elif arch in ["armv8", "aarch64"]:
    lib_candidates.append("/usr/lib/aarch64-linux-gnu/libnuma.so")
    lib_candidates.append("/usr/lib/aarch64-linux-gnu/libnuma.so.1")  # Add this
else:
    lib_candidates.append("/usr/lib/libnuma.so")
    lib_candidates.append("/usr/lib/libnuma.so.1")  # Add this
```

### 2. Match Source Version to Container

Check out the source version that matches the Docker container:

```bash
git checkout v1.2.0
```

**Important:** The source version must match the container version to avoid dependency mismatches (e.g., NCCL version conflicts).

### 3. Pull NVIDIA Development Container

```bash
docker pull nvcr.io/nvidia/tensorrt-llm/devel:1.2.0
```

### 4. Build with NVTX

Run the build inside the container with NVTX enabled:

```bash
docker run --rm \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --gpus=all \
  --volume $(pwd):/code/tensorrt_llm \
  --workdir /code/tensorrt_llm \
  nvcr.io/nvidia/tensorrt-llm/devel:1.2.0 \
  bash -c "python3 scripts/build_wheel.py --nvtx --clean -a 90-real --no-venv"
```

**Build flags explained:**
- `--nvtx`: Enable NVTX profiling markers in compiled C++ code
- `--clean`: Clean build directory before building
- `-a 90-real`: Build only for Hopper (SM 90) architecture to speed up compilation
- `--no-venv`: Use container's Python directly, avoiding virtual environment issues

**Build time:** 30-60 minutes depending on hardware.

### 5. Verify NVTX Support

Check that NVTX symbols are present:

```bash
nm -D tensorrt_llm/libs/libtensorrt_llm.so | grep -i nvtx | head -5
```

You should see symbols like `__cuda_nvtx3_func_attr` and `__cuda_nvtx3_func_name`.

## Output Locations

After successful build:

- **Main library:** `tensorrt_llm/libs/libtensorrt_llm.so` (~586 MB)
- **Plugin library:** `tensorrt_llm/libs/libnvinfer_plugin_tensorrt_llm.so` (~296 MB)
- **Wheel package:** `build/tensorrt_llm-1.2.0-*.whl`

## Troubleshooting

### Permission Denied on Build Directory

If you get permission errors cleaning the build directory, the files are owned by root (from Docker). Either:
- Use `sudo rm -rf cpp/build` before building
- Let the `--clean` flag handle it (runs as root inside container)

### NCCL Version Mismatch

If you see `Could NOT find NCCL: Found unsuitable version "X.Y", but required is at least "X.Z"`:
- Your source version doesn't match the container version
- Solution: Checkout the source version matching your container (e.g., `git checkout v1.2.0` for `devel:1.2.0`)

### Virtual Environment Issues

If the build fails with venv-related errors:
- Always use `--no-venv` flag
- Remove any existing `.venv-*` directories before building

### CUDA Version Issues

The container includes CUDA 13.1. If you need a different CUDA version:
- Use a different container version
- Check available tags at: https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tensorrt-llm/containers/devel/tags

## Notes

- The libnuma fix is preserved across version checkouts (Git tracks the modification)
- Files are owned by `root` after build (built inside Docker as root user)
- To build for multiple GPU architectures, change `-a 90-real` to `-a "80-real;86-real;89-real;90-real"` (increases build time significantly)
