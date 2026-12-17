# Unified simulator (v1.0 candidate)

Open explorer/simulator.html from a web server or GitHub Pages. It loads Pyodide 0.27.7 from jsDelivr and executes the same explorer/engine.py used by the CLI. Internet is required for the browser runtime unless self-hosted. Run locally with Python 3.10+:

    python explorer/engine.py --defaults > config.json
    python explorer/engine.py --config config.json
    python explorer/engine.py --config config.json --pareto
    python -m unittest discover -s tests

The simulator includes actual bit packing/unpacking of arbitrary N:8 masks, explicit custom finite FP/INT/Posit codebooks, quantization MSE, configurable LRU LLC, software-managed tile residency approximation, DMA and fabric service queues, banked DRAM open-row approximation, output-stationary GEMM tile execution, quality-gated scheduling and bounded joint Pareto sweep across explicit per-engine mode profiles, topology and CXL.mem bandwidth. All times ns; bandwidth GB/s = B/ns.

## Current event model and limitations

Jobs arrive chronologically. Each enabled accelerator runs at most one job at a time. Tile operations resume through a priority queue after shared-resource service; CPU dispatch, DMA, LLC, protocol links and banked DRAM are parameterized. TCM uses explicit whole-tile LRU allocation with output space reserved. Near-memory output readback is charged to CXL.mem. The model does not implement real CXL coherence state machines, flits, credit exchange, or exact DRAM command timing. Cache writes bypass allocation; addresses for immutable weights are private per engine. Outstanding request limits are modeled via a bandwidth ceiling, not an explicit credit pool. EDF uses a common relative deadline, so its job ordering is equivalent to arrival order unless the workload model is extended.

DSE supports optional engines[i].modes (list of dictionaries overriding mode fields), dse_topologies and dse_bandwidths. It bounds search at 256 points. Supply independent quality measurements and PPA values for each mode; default quality values are illustrative. The objective includes time, DRAM bytes, energy and area. Fixed default scores must not be treated as inference accuracy.

The INT, custom FP and Posit codebook and sparse codec utilities are functional but are not yet connected to end-to-end trained-model accuracy. No technology-specific PPA calibration is claimed. Browser execution requires network access to the Pyodide CDN. Actual Pages availability and browser regression remain separate checks.
