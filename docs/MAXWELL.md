# Maxwell `sm_50` support

This fork starts from Inkwell v0.2.5 (`701b056c504e`) and adds a source build for Maxwell, including the Tesla M10 (`compute capability 5.0`).

Stock v0.2.5 does not compile for `sm_50`. The release binary ships `sm_61` SASS plus forward PTX, and PTX JIT cannot run that image on Maxwell.

## What Maxwell lacks

`dp4a` / `IDP4A` starts at Pascal `sm_61`. CUDA 12.0 `ptxas` rejects it for `sm_50`:

```
Instruction 'dp4a' requires .target sm_61 or higher
```

The stock blocker was the unguarded `dp4a` in `crates/inkwell-cuda/cubin/exl3_moe_cubin.cu`.

Maxwell replacements that exist on the M10:

| Instruction | Role | Maxwell |
| --- | --- | --- |
| `dp4a` / `IDP4A` | 4-byte dot product | no, needs `sm_61` |
| `vmad` with `.b0`–`.b3` | four byte multiplies plus accumulate | yes, from `sm_20` |
| `prmt` | byte permute | yes, from `sm_20` |
| `XMAD` | integer multiply | yes on `sm_50` |

## Code changes

`crates/inkwell-cuda/kernels/exl3/maxwell_dot4.cuh` provides `inkwell_dp4a_s32` and `inkwell_dp4a_u32`.

- `sm_61+` keeps `__dp4a` / `dp4a.u32.u32`.
- Older device arches emit four `vmad` ops with byte selectors.
- Host code keeps the scalar form.

On the M10 those lower to `VMAD.S8.S8` and `VMAD.U8.U8`. `prmt` was not required.

Call sites that used `__dp4a` or unguarded `dp4a` now go through those helpers: `exl3_common.cuh`, `exl3_sgemv.cuh`, `exl3_moe_cubin.cu`, and the prefill/grouped/HC kernel bodies. The kernel-body guards that previously started at `__CUDA_ARCH__ >= 610` now start at `>= 500`, so Maxwell compiles the fallback bodies. Pascal-only `__CUDA_ARCH__ == 610` checks in `hc_f16_k.cuh` are unchanged.

`crates/inkwell-cuda/kernels/exl3/clang_ld_compat.cuh` declares the `__ldcs` / `__ldcg` overloads Clang 18–20 omit. nvcc keeps the CUDA toolkit declarations.

## Build

Requirements are the upstream ones, plus:

- CUDA Toolkit 12.x. CUDA 13 dropped Maxwell offline compilation.
- `INKWELL_CUDA_ARCH=sm_50`
- A host compiler CUDA 12.0 accepts. Ubuntu `g++` 13 needs `INKWELL_NVCC_CXX=/usr/bin/g++-12`.

```bash
export CUDA_HOME=/usr/local/cuda
export INKWELL_CUDA_ARCH=sm_50
export INKWELL_CUDA_CC=/usr/bin/clang++
export INKWELL_NVCC_CXX=/usr/bin/g++-12
cargo build --release -p inkwell-cli --features server
```

A successful `sm_50` build of this tree produced 24 cubins, all `sm_50`, with no `dp4a` in the SASS.

## Runtime

The int8 prefill and grouped kernels can launch on `sm_50` through the `vmad` fallback. `pf_dp4a_supported()` in `exl3_prefill.cu` now accepts compute capability `>= 50`. Pascal-only Q4 cubins and the `capability == 61` fused/k2 variants stay off on Maxwell.

On Maxwell the default remains the FP32 prefill fallback. `INKWELL_EXL3_PF_DP4A=2` uses the int8/`vmad` kernels for prefill. Decode rows stay on the existing GEMV path, and Maxwell does not launch the grouped int8 MoE kernels for decode or MTP verify.

Qwen4 opens GPU 0 only. A multi-card machine can run one process per GPU with `CUDA_VISIBLE_DEVICES`.

## Tesla M10 measurements

One Tesla M10, 8192 MiB, driver 550.54.15, Qwen4-35B-A3B EXL3 `v3-12GB`.

`inkwell bench --profile dedicated --ctx 4096 --prompt-len 512 --max-tokens 256 --warmup 1 --passes 4 --effort none --temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0.05 --seed 42`:

- median decode **14.8 tok/s**
- mean prefill **46.7 tok/s**
- `ram=10240/10240 (all)`, `ssd_reads=0`
- GPU 0 peak 7718 MiB

With `INKWELL_EXL3_PF_DP4A=2`, a 512-token prompt prefilled at about **52 tok/s**. A 64-token bench decode matched the FP32 fallback at **19.6 tok/s**. The int8 prefill is not bit-exact: a greedy continuation shared a prefix with the FP32 reply and then diverged. Longer sampled benches can therefore show a different decode rate even when decode stays on the GEMV path.

Four replica servers, one per M10, each held about 7.6 GiB. Concurrent requests completed on all four cards. Those servers are a deployment of this build, not a change to the engine's single-GPU open path.
