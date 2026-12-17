# Adapter contract

Use trusted local code only. Implement build(args) -> torch.nn.Module and evaluate(model,args) -> JSON-serializable metrics using the original task pipeline. Do not load another copy of the model inside evaluate: use the supplied quantized model. Preserve dataset split, preprocessing, postprocessing, coordinate units and metric implementation. Model-specific custom layers, attention matmuls, rendering kernels and recurrent/spiking dynamics are not automatically quantized by the common Conv2d/Linear wrapper. Some upstream models inspect layer attributes or fuse modules, so verify wrapper compatibility and report quantized coverage. Classical SLAM is not a neural quantization workload; modify its numerical kernels independently if desired.

Example:
    python accuracy/evaluate_workload.py --model tiny_yolov3 --adapter /path/to/adapter.py --data /data/kitti --checkpoint /models/tiny.pt --weight INT4 --activation INT8 --retained 4 --output results/tiny.json

No original checkpoints or source repositories are bundled. Adapter template is deliberately non-executable until implemented. The registry is a coverage inventory, not a claim that all original models have been reproduced.
