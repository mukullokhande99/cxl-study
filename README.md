# cxl-study — T-CXL

Joint precision–sparsity–bandwidth co-design for heterogeneous RISC-V-controlled AI accelerators over CXL.

## Architecture

Three selectable topologies: integrated accelerators + Type 3 memory (io/mem), external Type 1 accelerators + Type 3 memory (io/cache and io/mem), and Type 2 near-memory compute (io/cache/mem). All are analytical abstractions; not protocol implementations.

CV32E40P global controller; INT, FP and Posit accelerator clusters (PicoRV32, DMA, TCM, index decoder, systolic compute); shared LLC; CXL host bridge and Type-3 endpoint; single DRAM.

## Unified simulator (v1.0 candidate)

[Browser simulator](https://mukullokhande99.github.io/cxl-study/) (deployment not verified). Python CLI: `python explorer/engine.py`. Configuration: `python explorer/engine.py --defaults > config.json`. Regression tests: `python -m unittest discover -s tests`. See [simulator guide](docs/simulator.md) for model limitations.

## Unified website

The homepage combines architecture configuration, accelerator presets, simulation, Pareto DSE, JSON import/export and ADAS/XR command generation. Run locally: `python -m http.server 8000 --directory explorer`, then open http://localhost:8000/. Pyodide CDN access is required for simulation. The previous simulator.html URL redirects to the simulation section. Accuracy workloads run independently with PyTorch and user-provided checkpoints.

## GitHub Pages

In Settings > Pages, select GitHub Actions as source, then run the Publish T-CXL Explorer workflow manually. Private repository eligibility depends on plan. Pages may publish the explorer publicly even while the source repository is private. Review unpublished content first. The workflow publishes only explorer/.

## Neural-network accuracy evaluation

Optional PyTorch pipelines in [accuracy/](accuracy/) evaluate ADAS semantic segmentation and XR gaze regression independently with FP32/BF16 references, INT/FP/Posit operand precision combinations, N:8 pruning and layer overrides. Users provide datasets and trained checkpoints. See [accuracy guide](accuracy/README.md). Hardware calibration remains user-supplied. No dataset accuracy numbers are claimed.

## Reproduce
Python 3.10+; standard library only.

```bash
python run_all.py
```

Generates results/tcxl_dse.csv (7,416 cases), results/hierarchy_bw.csv (59,616 cases), and results/tcxl_scheduler_demo.csv (12 job-policy rows). Runs four smoke tests. Generated CSVs are ignored by Git.

## Status
Analytical footprint, synthetic GEMM latency, traffic, bandwidth ceilings and toy scheduling only. No accuracy, actual cache behavior, CXL protocol compliance or silicon measurement claims. See [methodology](docs/methodology.md).

## License

[MIT](LICENSE). Repository visibility and publication are controlled separately. Synthetic PPA inputs are not measured results.
