# Unified simulator (v1.0 candidate)

Open explorer/simulator.html from a web server or GitHub Pages. It loads Pyodide 0.27.7 from jsDelivr and executes the same explorer/engine.py used by the CLI. Internet is required for the browser runtime unless self-hosted. Run locally with Python 3.10+:

    python explorer/engine.py --defaults > config.json
    python explorer/engine.py --config config.json
    python explorer/engine.py --config config.json --pareto
    python -m unittest discover -s tests

The simulator includes actual bit packing/unpacking of arbitrary N:8 masks, explicit custom finite FP/INT/Posit codebooks, quantization MSE, configurable LRU LLC, direct-mapped TCM residency approximation, DMA and fabric service queues, banked DRAM open-row approximation, output-stationary GEMM tile execution, quality-gated scheduling and retained-ratio Pareto sweep. All times ns; bandwidth GB/s = B/ns.

Important limits: the cache model treats TCM as a direct-mapped cache rather than software-managed allocation; writes bypass caches and do not model invalidations. Job processing is deterministic reservation order, not a causally ordered concurrent event simulation. EDF currently shares earliest-finish assignment because all jobs have the same relative deadline and are processed in arrival order. DRAM activation counts are model outputs, not measured commands. Near-memory models local operand traffic only; host result data and coherent host access are not yet modeled. Integrated topology excludes CXL.io command traffic. Quality is user-supplied, not network accuracy; numeric utilities are independent of timing model. FP formats use custom finite conventions, not exact standardized FP8. PPA inputs are placeholders and baseline uses the same configured cluster power/area. Pareto sweep varies retained ratios only and holds quality fixed; not accuracy-validated optimization. Shared traffic scheduling and cache coherence are abstractions. The legacy explorer and sweep remain separate historical analytical tools.

No claim of protocol compliance, cycle-accurate execution, calibrated PPA or actual model inference accuracy. Browser runtime and Pages deployment require independent verification.
