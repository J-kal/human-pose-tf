"""
Convert trained model to TFLite format.

This script handles:
1. Standard float32 conversion
2. Float16 quantization
3. Full int8 quantization (requires representative dataset)
4. QAT model conversion (if model was trained with QAT)

================================================================================
QUANTIZATION OPTIONS:
================================================================================

1. Float32 (no quantization):
   python convert_to_tflite.py --model-path <model> --output model_float32.tflite

2. Float16 (2x smaller, slight speedup):
   python convert_to_tflite.py --model-path <model> --output model_float16.tflite \\
                               --quantize float16

3. Int8 (4x smaller, fastest on MCU):
   python convert_to_tflite.py --model-path <model> --output model_int8.tflite \\
                               --quantize int8 --representative-dataset <path>

4. QAT model (best accuracy for int8):
   # First train with --enable-qat flag, then:
   python convert_to_tflite.py --model-path <qat_model> --output model_qat_int8.tflite \\
                               --quantize int8 --representative-dataset <path>

================================================================================
"""

import argparse
import os
import numpy as np
import tensorflow as tf

from datasets.coco import create_train_dataset


def create_representative_dataset(dataset_path, images_folder, num_samples=100):
    """
    Create a representative dataset generator for int8 quantization calibration.
    
    This function is crucial for post-training quantization. It provides sample
    inputs that the converter uses to determine the dynamic range of activations.
    
    Args:
        dataset_path: Path to training labels pickle file
        images_folder: Path to images folder
        num_samples: Number of samples to use for calibration
        
    Returns:
        Generator function for representative dataset
    """
    print(f"Creating representative dataset with {num_samples} samples...")
    
    # Create dataset
    dataset = create_train_dataset(
        dataset_path, images_folder,
        batch_size=1, shuffle=False
    )
    
    # Collect samples
    samples = []
    for batch in dataset.take(num_samples):
        images = batch[0]  # First element is images
        samples.append(images.numpy())
    
    def representative_dataset():
        for sample in samples:
            yield [sample.astype(np.float32)]
    
    return representative_dataset


def convert_to_tflite(model_path, output_path, quantize='none', 
                      representative_dataset_path=None, images_folder=None):
    """
    Convert Keras model to TFLite format.
    
    Args:
        model_path: Path to saved Keras model
        output_path: Output TFLite file path
        quantize: Quantization mode - 'none', 'float16', 'int8'
        representative_dataset_path: Path to dataset for int8 calibration
        images_folder: Path to images folder for int8 calibration
        
    ================================================================================
    QUANTIZATION DETAILS:
    ================================================================================
    
    Float16 Quantization:
    - Reduces model size by ~2x
    - Minimal accuracy loss
    - Works on all hardware
    - No calibration data required
    
    Int8 Quantization:
    - Reduces model size by ~4x
    - Fastest inference on MCU/edge devices
    - Requires representative dataset for calibration
    - Best results with QAT-trained model
    
    Dynamic Range Quantization:
    - Only quantizes weights (not activations)
    - Good balance of size and accuracy
    - No calibration data required
    
    ================================================================================
    """
    print(f"Loading model from: {model_path}")
    model = tf.keras.models.load_model(model_path)
    
    print("Creating TFLite converter...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    if quantize == 'float16':
        print("Applying float16 quantization...")
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        
    elif quantize == 'int8':
        print("Applying int8 quantization...")
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        # Set int8 quantization specs
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.uint8
        converter.inference_output_type = tf.float32  # Keep output as float for accuracy
        
        # Representative dataset is required for int8 quantization
        if representative_dataset_path and images_folder:
            rep_dataset = create_representative_dataset(
                representative_dataset_path, images_folder
            )
            converter.representative_dataset = rep_dataset
        else:
            print("Warning: No representative dataset provided.")
            print("Using dynamic range quantization instead of full int8.")
            print("For full int8 quantization, provide --representative-dataset and --images-folder")
            # Fall back to dynamic range quantization
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
            
    elif quantize == 'dynamic':
        print("Applying dynamic range quantization...")
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
    else:
        print("No quantization applied (float32)...")
    
    # Convert
    print("Converting model...")
    tflite_model = converter.convert()
    
    # Save
    print(f"Saving TFLite model to: {output_path}")
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    # Print model size
    original_size = os.path.getsize(model_path) if os.path.isfile(model_path) else 0
    tflite_size = os.path.getsize(output_path)
    print(f"\nTFLite model size: {tflite_size / (1024*1024):.2f} MB")
    if original_size > 0:
        print(f"Size reduction: {(1 - tflite_size/original_size)*100:.1f}%")
    
    # Verify the model
    print("\nVerifying TFLite model...")
    interpreter = tf.lite.Interpreter(model_path=output_path)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"Input shape: {input_details[0]['shape']}")
    print(f"Input dtype: {input_details[0]['dtype']}")
    print(f"Number of outputs: {len(output_details)}")
    for i, output in enumerate(output_details):
        print(f"  Output {i}: shape={output['shape']}, dtype={output['dtype']}")
    
    print("\nConversion complete!")
    return output_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Convert model to TFLite')
    parser.add_argument('--model-path', type=str, required=True,
                        help='Path to saved Keras model')
    parser.add_argument('--output', type=str, required=True,
                        help='Output TFLite file path')
    parser.add_argument('--quantize', type=str, default='none',
                        choices=['none', 'float16', 'int8', 'dynamic'],
                        help='Quantization mode')
    parser.add_argument('--representative-dataset', type=str,
                        help='Path to representative dataset labels (for int8)')
    parser.add_argument('--images-folder', type=str,
                        help='Path to images folder (for int8)')
    
    args = parser.parse_args()
    
    convert_to_tflite(
        args.model_path,
        args.output,
        args.quantize,
        args.representative_dataset,
        args.images_folder
    )

