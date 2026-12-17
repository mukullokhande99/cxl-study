"""Copy and adapt using the ORIGINAL workload implementation.
Do not substitute an unrelated network or metric.
"""
def build(args):
    # Import original model and load args.checkpoint strictly.
    raise NotImplementedError("Provide original architecture and checkpoint")
def evaluate(model,args):
    # Use original held-out split, preprocessing, postprocessing and metric.
    # Return JSON-serializable metric values, including sample count.
    raise NotImplementedError("Provide original task evaluator")
