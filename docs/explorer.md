# Architecture Explorer

## Quick start

Download or clone this repository and open explorer/index.html in a modern browser. No server, package manager or network access is required. On GitHub, use the file's Raw/download control and save the HTML locally; the repository file view itself does not execute HTML.

## Configuration

1. Enable any nonempty subset of INT, FP and Posit clusters. The default is INT only.
2. Select a numerical preset, or override the operand bit width and independent MACs per PE per cycle. The preset is a label; overrides determine the model.
3. Set array dimensions, frequency, TCM and DMA interface widths, control overhead and sparse mapping efficiency.
4. Select N:8 retained weights and pattern, bitmap, coordinate or dense-masked storage.
5. Set the common LLC, CXL and single DRAM parameters, including conditional hit rate and outstanding transaction limits.
6. Set GEMM dimensions, output width, encoded block size and descriptor/scale overhead.
7. Substitute your own area and active power inputs. Defaults are synthetic placeholders; no technology or process node is claimed.

The LLC and TCM capacity fields are annotations in this release, not inputs to an actual cache replacement simulation. Supply effective hit rates independently. DMA is assumed to run at array frequency. CPU-mediated bandwidth is an ideal upper bound.

## Outputs

- Aligned weight storage and modeled DRAM bytes.
- Single-cluster and batch GEMM latency relative to dense BF16.
- Dense array-boundary input bandwidth and TCM feed ceiling.
- Peak arithmetic throughput and aggregate configured area/power.
- Illustrative active energy and DRAM byte energy.

For combined configurations, one independent GEMM is assigned to each enabled cluster. Shared LLC and remote service times are summed; independent local/compute times are maximized. This is a simplified batch model, not arbitrary graph partitioning or a validated multi-tenant scheduler. BF16 uses the same number of arrays, matching dimensions, frequencies and memory assumptions. No accuracy constraint is enforced.

## Reproducibility

Export configuration JSON; import it later to reproduce the same inputs. The CSV sweep enumerates preset formats, N:8 modes, index codecs and CXL bandwidth points for each enabled cluster independently. It does not enumerate joint multi-cluster scheduling permutations or custom format overrides. Sweep results are analytical estimates, not trained-model accuracy or measured hardware data.

## Validation limitations

The browser model and the original Python sweep use different timing/accounting assumptions. Results are not expected to match until a common model schema and cross-backend tests are introduced. Browser UI has not yet been regression-tested. Do not use the tool for silicon sign-off, CXL compliance, or accuracy-matched claims.

See [methodology](methodology.md) and [model contract](model-contract.md).
