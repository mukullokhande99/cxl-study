# Analytical model contract

## Units and provenance

Decimal GB/s equals bytes/ns. MHz / 1000 gives GHz (cycles/ns). MAC is one multiply-accumulate, conventionally two arithmetic operations. Area is mm², active power mW, energy µJ. PPA defaults are synthetic examples; user-entered values remain estimates unless independently characterized. Record technology node, voltage, corner, clock, tool, report date, measurement boundary and source alongside each future PPA dataset.

## Storage
For N retained values out of 8 at p bits, payload is Np. Pattern index requires ceil(log2(binomial(8,N))) bits, bitmap 8 bits, coordinate 3N bits (no positional index for fully dense or fully empty groups). Sparse tag and block overhead are added. Encoded blocks are rounded up to 64 B. Last partial compressed block is conservatively allocated as a full block. BF16 dense weights are packed and aligned without compressed-block metadata. Dense-masked mode executes dense; binary zero encoding requires additional validation.

## Performance
Peak MAC/cycle = rows * columns * independent SIMD throughput.
Dense boundary demand = (rows+columns)*p*SIMD*f/8 GB/s with f in GHz. This assumes equal activation/weight precision and independent lane inputs.
Compute cycles = ceil(M/rows)*ceil(N/columns)*(ceil(K*retained_fraction/SIMD)+rows+columns-2), divided by mapping efficiency. Empty sparse tiles bypass arithmetic. TCM feed ceiling and decoder overhead increase modeled compute time.
Remote service rate = min(CXL payload bandwidth, DRAM bandwidth, outstanding*64/RTT_ns).
Conditional TCM and LLC read hit rates reduce downstream read bytes; output traffic is charged to DRAM.
DMA and LLC service, control latency and remote service are accounted separately. No perfect overlap is assumed within a cluster. The combined batch approximation sums shared stages and maximizes independent stages.

## Energy
Cluster active power times modeled single-cluster elapsed duration; shared active power times modeled batch duration; DRAM bytes times supplied energy per byte. This is not a detailed power-state or DRAM command model. Do not interpret area or power placeholders as predicted ASIC PPA, or use them for claims against published designs.

## Planned extensions
Separate weight/activation formats, arbitrary accelerator registration, actual packed codec tests, tile trace-driven LLC/TCM model, request-level queues, trace-based scheduling, calibrated PPA profiles and a shared Python/browser numerical contract.
