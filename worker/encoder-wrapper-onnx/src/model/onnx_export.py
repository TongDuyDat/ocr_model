import torch
import torch.onnx
import os

def export_to_onnx(model, sample_input, output_path, input_names=None, output_names=None, dynamic_axes=None):
    """
    Export EncoderWrapper model to ONNX format
    
    Args:
        model: EncoderWrapper instance
        sample_input: Example input tensor for tracing
        output_path: Path to save the ONNX model
        input_names: Names for the input nodes
        output_names: Names for the output nodes
        dynamic_axes: Dictionary specifying dynamic axes
    """
    if input_names is None:
        input_names = ["input_image"]
    
    if output_names is None:
        output_names = ["encoder_memory"]
    
    if dynamic_axes is None:
        # Default dynamic axes configuration
        dynamic_axes = {
            "input_image": {0: "batch_size", 2: "height", 3: "width"},
            "encoder_memory": {0: "sequence_length", 1: "batch_size"}
        }
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Export model to ONNX
    torch.onnx.export(
        model,
        sample_input,
        output_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        verbose=False
    )
    
    print(f"Model exported to {output_path}")
    
    # Verify the exported model
    try:
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX model verification successful!")
    except ImportError:
        print("ONNX package not available. Skipping verification.")
    except Exception as e:
        print(f"ONNX model verification failed: {e}")