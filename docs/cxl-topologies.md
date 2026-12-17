# CXL topology options

A: internal clusters use an internal interconnect and LLC. Type 3 endpoint uses io and mem. B: external Type 1 clusters use io and cache, host-mediated accesses to Type 3 memory use mem. C: Type 2 endpoint includes compute and single DRAM; local compute accesses DRAM without crossing the external link. Host traffic is a configurable fraction, not a measured trace.

CXL.cache is device access to host-owned memory under host coherence, not a synonym for LLC. TCM is scratchpad, not automatically coherent. CXL.io handles configuration, MMIO and conventional DMA; the preview models only illustrative command overhead. Coherence byte multiplier is a sensitivity parameter, not snoop protocol simulation. Separate protocol service times are summed; no flit multiplexing or protocol state machine. CV32E40P requires a separate host bridge and coherence infrastructure.

References: https://www.kernel.org/doc/html/latest/driver-api/cxl/devices/device-types.html and https://computeexpresslink.org/blog/questions-from-the-compute-express-link-exploring-coherent-memory-and-innovative-use-cases-webinar-2341/

Release status: v1.0 preview, not validated v1.0. Actual cache state, DMA transaction queues, numerical emulation, accuracy profiling, joint scheduler, PPA provenance per mode, shared Python/JS backend and browser testing remain pending. MIT license is present; public release remains pending.
