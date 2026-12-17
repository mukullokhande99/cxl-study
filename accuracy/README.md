# Independent ADAS and XR accuracy evaluation

Install with python -m pip install -r accuracy/requirements.txt. Use a separate virtual environment and a matching PyTorch/torchvision CPU or CUDA build.

ADAS: Cityscapes validation semantic segmentation, DeepLabV3 ResNet50 with a 19-class checkpoint trained using the documented 1024x512 preprocessing. Obtain the dataset from https://www.cityscapes-dataset.com/ under its terms. Provide a raw state_dict matching torchvision deeplabv3_resnet50(num_classes=19,aux_loss=False). No checkpoint or dataset is bundled.

    python accuracy/adas/evaluate.py --root /data/cityscapes --checkpoint /models/adas.pt --weight INT4 --activation INT8 --retained 4 --device cuda --output results/adas.json

XR: image-based gaze regression proxy, ResNet18 with 3-vector head. Provide a trained checkpoint and a held-out subject-disjoint CSV manifest with columns image,gx,gy,gz (image paths relative to manifest, gaze vectors in a consistent coordinate convention). E.g. a properly preprocessed MPIIGaze or ETH-XGaze split, subject to dataset terms. Use the same crop, normalization and coordinate convention as checkpoint training. Not a full XR tracking pipeline.

    python accuracy/xr/evaluate.py --manifest /data/xr/val.csv --checkpoint /models/gaze.pt --weight Posit4 --activation Posit8 --retained 4 --device cuda --output results/xr.json

Each run reports FP32, dense BF16 and candidate task metrics. BF16 rounds Conv/Linear weights and inputs to BF16 then uses FP32 arithmetic, not native BF16 kernel timing. Candidate uses nearest-codebook fake quantization with dynamic tensor activation scaling and per-output-channel weight scaling; FP32 biases/accumulators and other operators. Pruning selects top-N magnitude per contiguous 8 weights along flattened input dimension, padding tails; pruned values remain exact zero even for binary codes. Not a hardware-compatible shared-mask execution guarantee. No QAT, no learned calibration, no native low-bit timing. Custom FP conventions match engine.py (finite exponents, E1M0/E0M1 special limitations); Posit es defaults to 1. Test models are not bundled or trained here.

Modes: INT1/2/4/8, FP2_E1M0, FP2_E0M1, FP4_E2M1, FP4_E3M0, FP8_E4M3, FP8_E5M2, Posit4/8. Use --overrides JSON mapping exact module names to weight, activation, retained, es for mixed layers.

    python accuracy/sweep.py adas --out results/adas_sweep --weights INT2 INT4 --activations INT4 INT8 --cross --ratios 8 4 2 -- --root /data/cityscapes --checkpoint /models/adas.pt --device cuda

    python accuracy/sweep.py xr --out results/xr_sweep --weights FP4_E2M1 Posit4 --activations FP8_E4M3 Posit8 --cross --ratios 8 4 -- --manifest /data/xr/val.csv --checkpoint /models/gaze.pt --device cuda

Cross-family W/A is a software sensitivity experiment only, not a claim that any supplied accelerator implements it. Same-family mixed-width modes also require explicit hardware support. Independent same-format sweeps are the default. Results contain configuration and metrics; users must map measured quality to simulator modes only when execution support and pruning constraints match. For segmentation use candidate mIoU relative to BF16; for gaze use absolute angular error or a predeclared allowable degradation rather than treating lower error as a higher score without conversion. Do not tune on test sets.

Hardware PPA calibration is intentionally user-supplied. No actual dataset accuracy results are claimed.
