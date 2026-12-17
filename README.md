# cxl-study — T-CXL

Joint precision–sparsity–bandwidth co-design for heterogeneous RISC-V-controlled AI accelerators over CXL.

## Architecture
CV32E40P global controller; INT, FP and Posit accelerator clusters (PicoRV32, DMA, TCM, index decoder, systolic compute); shared LLC; CXL host bridge and Type-3 endpoint; single DRAM.

## Reproduce
Python 3.10+; standard library only.

```bash
python run_all.py
```

Generates results/tcxl_dse.csv (7,416 cases), results/hierarchy_bw.csv (59,616 cases), and results/tcxl_scheduler_demo.csv (12 job-policy rows). Runs four smoke tests. Generated CSVs are ignored by Git.

## Status
Analytical footprint, synthetic GEMM latency, traffic, bandwidth ceilings and toy scheduling only. No accuracy, actual cache behavior, CXL protocol compliance or silicon measurement claims. See [methodology](docs/methodology.md).

Private unpublished research. No release license selected.
