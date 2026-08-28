# MatrixFold

AlphaFold2 structure prediction inference for ARM CPUs (Kunpeng / ARMv9 with SVE/SME). Built on Intel [open-omics-alphafold](https://github.com/IntelLabs/open-omics-alphafold) and [FastFold](https://github.com/hpcaitech/FastFold), with a PyTorch model and custom kernels (KBLAS, INT8 quantized attention, FP16).

## Features

- PyTorch inference (`alphafold_pytorch_jit`), compatible with official AlphaFold2 weights
- ARM-native ops: KBLAS GEMM, SVE/SME quantized attention, rigid-body transforms (r3)
- FP16 / INT8 mixed precision
- Multi-process NUMA binding and distributed inference
- Full pipeline: MSA preprocessing, model inference, and Amber relaxation

## Layout

```
MatrixFold/
├── alphafold_pytorch_jit/   # PyTorch model
├── af2_extension/           # C++ extensions (kblas_op / r3_op / quan_attn)
├── fastfold/                # FastFold data pipeline and model components
├── runners/                 # Timing and feature I/O
├── run_preprocess.py        # MSA / feature preprocessing
├── run_af2.py               # Main inference entry (distributed)
├── run_modelinfer_pytorch_jit.py
├── run_amber.py             # Amber energy minimization
├── extract_params.py        # Split official npz weights into npy
├── bind_launch.py           # Multi-process + NUMA launcher
└── conda_requirements.yml
```

## Requirements

- ARM64 Linux; ARMv9 (SVE / SME) recommended
- Huawei HPCKit (KML / KBLAS / HMPI), default path `/opt/HPCKit/latest`
- Conda env from `conda_requirements.yml`: PyTorch 2.0.1, OpenMM 8.0, hh-suite, HMMER, kalign, etc.
- Official AlphaFold2 parameters and databases (UniRef, MGnify, BFD, PDB70, etc.)

```bash
conda env create -f conda_requirements.yml
conda activate iaf2

# Build C++ extensions
cd af2_extension
python setup.py install
```

Extract official `params_model_*.npz` weights first:

```bash
python extract_params.py --input /path/to/params_model_1.npz --output_dir $HOME/weights/extracted/model_1
```

Optional submodules:

```bash
git submodule update --init --recursive
```

## Usage

### 1. Preprocessing

Run MSA and template search on FASTA sequences and write `processed_features.npz`:

```bash
bash online_preproc_baremetal.sh <home> <data_dir> <fasta_dir> <out_dir>
```

Or call the Python script directly:

```bash
python run_preprocess.py \
  --n_cpu 64 \
  --fasta_paths samples/T1084.fa \
  --output_dir experiments \
  --model_names=model_1 \
  --data_dir /path/to/af2data \
  --uniref90_database_path ... \
  --mgnify_database_path ... \
  --bfd_database_path ... \
  --uniref30_database_path ... \
  --pdb70_database_path ... \
  --template_mmcif_dir ... \
  --obsolete_pdbs_path ... \
  --max_template_date=2022-01-01
```

### 2. Inference

```bash
# Single process
python run_af2.py T1084 /path/to/processed_features.npz

# Multi-process + NUMA (nproc, start_numa)
bash af2_run.sh T1084 /path/to/processed_features.npz 1 0
```

Outputs are written to `output_dir/pdb/` and `output_dir/pkl/`.

Alternatively, use the Intel-style wrapper:

```bash
bash online_inference_baremetal.sh <conda_env> <home> <data_dir> <fasta_dir> <out_dir> model_1
```

### 3. Amber relaxation

```bash
bash one_amber.sh <home> <data_dir> <fasta_dir> <out_dir> model_1
```

## Environment variables

| Variable | Description |
|----------|-------------|
| `AF2_FP16=1` | FP16 inference |
| `USE_BGEMM=1` | KBLAS gating attention |
| `AF2_INT8=1` | INT8 quantized attention |
| `USE_TPP=1` | Intel TPP extension (x86; usually off on ARM) |
| `OMP_NUM_THREADS` | OpenMP thread count |

## Acknowledgments

- [AlphaFold](https://github.com/google-deepmind/alphafold) (DeepMind)
- [open-omics-alphafold](https://github.com/IntelLabs/open-omics-alphafold) (Intel)
- [FastFold](https://github.com/hpcaitech/FastFold)

## License

Apache License 2.0
