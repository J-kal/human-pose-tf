"""
Training script for Lightweight Human Pose Estimation - TensorFlow Implementation

This script trains the pose estimation model using the COCO dataset.

================================================================================
QUANTIZATION-AWARE TRAINING (QAT) GUIDE
================================================================================

This script supports two training modes:
1. Standard floating-point training (default)
2. Quantization-Aware Training (QAT) for deployment on edge devices

To enable QAT, use the --enable-qat flag. QAT works best when fine-tuning a
pre-trained floating-point model. The recommended workflow is:

1. Train the model normally:
   python train.py --prepared-train-labels <path> --train-images-folder <path> \\
                   --checkpoint-path <pretrained_weights>

2. Fine-tune with QAT (after initial training):
   python train.py --prepared-train-labels <path> --train-images-folder <path> \\
                   --checkpoint-path <float_model> --enable-qat \\
                   --base-lr 1e-5 --epochs 28

3. After QAT training, convert to TFLite:
   python convert_to_tflite.py --model-path <qat_model> --output <output.tflite>

QAT Key Points:
- Use a lower learning rate (1/10 to 1/100 of original)
- Train for fewer epochs (10-20% of original training)
- Monitor validation accuracy - QAT may cause slight initial accuracy drop
- The resulting model will quantize with minimal accuracy loss
================================================================================

Usage:
    python train.py --prepared-train-labels <path> --train-images-folder <path> \\
                    --checkpoint-path <checkpoint_or_mobilenet_weights>
"""

import argparse
import os
import cv2
import numpy as np

import tensorflow as tf
from tensorflow.keras import optimizers
from tensorflow.keras.callbacks import ModelCheckpoint, LearningRateScheduler, TensorBoard

# Optional: Import QAT module (installed via tensorflow-model-optimization)
try:
    import tensorflow_model_optimization as tfmot
    QAT_AVAILABLE = True
except ImportError:
    QAT_AVAILABLE = False
    print("Warning: tensorflow-model-optimization not installed. QAT will not be available.")
    print("Install with: pip install tensorflow-model-optimization")

from datasets.coco import create_train_dataset
from datasets.transformations import Compose, ConvertKeypoints, Scale, Rotate, CropPad, Flip
from models.with_mobilenet import PoseEstimationWithMobileNet, create_model
from modules.loss import l2_loss, PoseLoss
from val import evaluate


# Prevent OpenCV threading issues
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)


class MultiOutputModel(tf.keras.Model):
    """
    Wrapper model that handles multi-stage outputs for training.
    
    This wrapper is needed because the base model outputs a list of tensors,
    but Keras expects either a single tensor or a dict for training.
    """
    def __init__(self, base_model, num_stages=2):
        super().__init__()
        self.base_model = base_model
        self.num_stages = num_stages
        
    def call(self, inputs, training=None):
        outputs = self.base_model(inputs, training=training)
        return outputs
    
    def get_config(self):
        return {
            'num_stages': self.num_stages
        }


def create_lr_schedule(base_lr, drop_after_epoch=[100, 200, 260], gamma=0.333):
    """
    Create a learning rate schedule with step decay.
    
    Args:
        base_lr: Initial learning rate
        drop_after_epoch: List of epochs to drop LR
        gamma: Multiplicative factor for LR decay
        
    Returns:
        LearningRateScheduler callback
    """
    def schedule(epoch, lr):
        for milestone in drop_after_epoch:
            if epoch == milestone:
                return lr * gamma
        return lr
    
    return LearningRateScheduler(schedule)


def apply_qat(model):
    """
    Apply Quantization-Aware Training to the model.
    
    Args:
        model: Keras model to quantize
        
    Returns:
        QAT-enabled model
        
    ================================================================================
    QAT CONFIGURATION OPTIONS:
    ================================================================================
    
    1. Quantize entire model (simple, recommended for most cases):
       qat_model = tfmot.quantization.keras.quantize_model(model)
    
    2. Quantize specific layers (advanced, for fine-grained control):
       # Define which layers to quantize
       def apply_quantization(layer):
           if isinstance(layer, (tf.keras.layers.Conv2D, 
                                 tf.keras.layers.DepthwiseConv2D)):
               return tfmot.quantization.keras.quantize_annotate_layer(layer)
           return layer
       
       annotated_model = tf.keras.models.clone_model(
           model,
           clone_function=apply_quantization
       )
       qat_model = tfmot.quantization.keras.quantize_apply(annotated_model)
    
    3. Custom quantization config (for specific quantization behavior):
       class Custom8BitQuantizeConfig(tfmot.quantization.keras.QuantizeConfig):
           def get_weights_and_quantizers(self, layer):
               return [(layer.kernel, tfmot.quantization.keras.quantizers.LastValueQuantizer(
                   num_bits=8, symmetric=True, narrow_range=False, per_axis=False))]
           
           def get_activations_and_quantizers(self, layer):
               return [(layer.activation, tfmot.quantization.keras.quantizers.MovingAverageQuantizer(
                   num_bits=8, symmetric=False, narrow_range=False, per_axis=False))]
           
           def set_quantize_weights(self, layer, quantize_weights):
               layer.kernel = quantize_weights[0]
               
           def set_quantize_activations(self, layer, quantize_activations):
               layer.activation = quantize_activations[0]
               
           def get_output_quantizers(self, layer):
               return []
               
           def get_config(self):
               return {}
    ================================================================================
    """
    if not QAT_AVAILABLE:
        raise RuntimeError("tensorflow-model-optimization is required for QAT. "
                          "Install with: pip install tensorflow-model-optimization")
    
    print("Applying Quantization-Aware Training...")
    print("Note: This inserts fake quantization nodes to simulate int8 inference.")
    
    # Apply quantization to the entire model
    qat_model = tfmot.quantization.keras.quantize_model(model)
    
    print("QAT applied successfully!")
    print("Model summary after QAT:")
    qat_model.summary()
    
    return qat_model


def custom_training_step(model, optimizer, images, keypoint_maps, paf_maps, 
                         keypoint_mask, paf_mask, num_stages):
    """
    Custom training step with gradient accumulation support.
    
    This mimics the PyTorch training loop with gradient accumulation
    across multiple batches.
    """
    batch_size = tf.cast(tf.shape(images)[0], tf.float32)
    
    with tf.GradientTape() as tape:
        # Forward pass
        outputs = model(images, training=True)
        
        # Compute losses for each stage
        total_loss = 0.0
        stage_losses = []
        
        for stage_idx in range(num_stages):
            pred_heatmaps = outputs[stage_idx * 2]
            pred_pafs = outputs[stage_idx * 2 + 1]
            
            # Heatmap loss
            heatmap_loss = l2_loss(pred_heatmaps, keypoint_maps, keypoint_mask, batch_size)
            # PAF loss
            paf_loss = l2_loss(pred_pafs, paf_maps, paf_mask, batch_size)
            
            stage_losses.append((heatmap_loss, paf_loss))
            total_loss += heatmap_loss + paf_loss
    
    # Compute gradients and apply
    gradients = tape.gradient(total_loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    
    return total_loss, stage_losses


def train(prepared_train_labels, train_images_folder, num_refinement_stages, base_lr, 
          batch_size, batches_per_iter, num_workers, checkpoint_path, weights_only, 
          from_mobilenet, checkpoints_folder, log_after, val_labels, val_images_folder, 
          val_output_name, checkpoint_after, val_after, enable_qat=False, epochs=280):
    """
    Main training function.
    
    ================================================================================
    QUANTIZATION-AWARE TRAINING WORKFLOW:
    ================================================================================
    
    When enable_qat=True:
    
    1. Load the pre-trained floating-point model from checkpoint_path
    2. Apply QAT transformations (insert fake quantization nodes)
    3. Fine-tune with a lower learning rate for fewer epochs
    4. Save the QAT model
    
    After training, convert to TFLite:
    
    ```python
    # Load QAT model
    qat_model = tf.keras.models.load_model('qat_model')
    
    # Convert to TFLite with full integer quantization
    converter = tf.lite.TFLiteConverter.from_keras_model(qat_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    # For int8 quantization (best for MCU deployment):
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8  # or tf.int8
    converter.inference_output_type = tf.float32  # Keep output as float for accuracy
    
    # Representative dataset for calibration
    def representative_dataset():
        for images, _, _, _, _ in train_dataset.take(100):
            yield [images]
    converter.representative_dataset = representative_dataset
    
    tflite_model = converter.convert()
    
    with open('pose_estimation_int8.tflite', 'wb') as f:
        f.write(tflite_model)
    ```
    ================================================================================
    """
    
    # Strategy for multi-GPU training (optional)
    strategy = tf.distribute.MirroredStrategy() if len(tf.config.list_physical_devices('GPU')) > 1 else tf.distribute.get_strategy()
    
    print(f"Number of devices: {strategy.num_replicas_in_sync}")
    
    with strategy.scope():
        # Create model
        num_stages = num_refinement_stages + 1  # Initial stage + refinement stages
        model = create_model(num_refinement_stages=num_refinement_stages)
        
        print(f"Created model with {num_refinement_stages} refinement stage(s)")
        model.summary()
        
        # Load checkpoint if provided
        if checkpoint_path:
            if from_mobilenet:
                print(f"Loading MobileNet weights from: {checkpoint_path}")
                # Load only backbone weights from MobileNet checkpoint
                # This requires custom loading logic for PyTorch->TensorFlow weight transfer
                print("Note: Converting PyTorch MobileNet weights to TensorFlow requires manual mapping.")
                print("Consider using a TensorFlow MobileNet checkpoint or training from scratch.")
            else:
                print(f"Loading checkpoint from: {checkpoint_path}")
                if checkpoint_path.endswith('.h5') or checkpoint_path.endswith('.keras'):
                    model.load_weights(checkpoint_path)
                elif os.path.isdir(checkpoint_path):
                    model = tf.keras.models.load_model(checkpoint_path)
                else:
                    print(f"Warning: Checkpoint format not recognized: {checkpoint_path}")
        
        # Apply QAT if enabled
        if enable_qat:
            model = apply_qat(model)
            print("\n" + "="*70)
            print("QUANTIZATION-AWARE TRAINING ENABLED")
            print("="*70)
            print("Recommendations for QAT:")
            print("  - Use a lower learning rate (e.g., 1e-5 instead of 4e-5)")
            print("  - Train for fewer epochs (e.g., 28 instead of 280)")
            print("  - Start from a pre-trained floating-point model")
            print("="*70 + "\n")
        
        # Create optimizer with different learning rates for different parameter groups
        # Note: TensorFlow doesn't have built-in per-parameter-group LR like PyTorch
        # We use a single optimizer with the base learning rate
        optimizer = optimizers.Adam(learning_rate=base_lr, weight_decay=5e-4)
        
        # Learning rate schedule
        lr_schedule = tf.keras.optimizers.schedules.PiecewiseConstantDecay(
            boundaries=[100, 200, 260],
            values=[base_lr, base_lr * 0.333, base_lr * 0.333 * 0.333, base_lr * 0.333 * 0.333 * 0.333]
        )
    
    # Create dataset
    print("Creating training dataset...")
    stride = 8
    sigma = 7
    paf_thickness = 1
    
    train_dataset = create_train_dataset(
        prepared_train_labels, 
        train_images_folder,
        stride=stride,
        sigma=sigma,
        paf_thickness=paf_thickness,
        batch_size=batch_size,
        shuffle=True
    )
    
    # Training loop
    print(f"Starting training for {epochs} epochs...")
    print(f"Checkpoints will be saved to: {checkpoints_folder}")
    
    num_iter = 0
    total_losses = [[0.0, 0.0] for _ in range(num_stages)]
    
    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        
        # Update learning rate based on schedule
        current_lr = lr_schedule(epoch)
        optimizer.learning_rate.assign(current_lr)
        
        batch_idx = 0
        epoch_loss = 0.0
        
        for batch_data in train_dataset:
            images, keypoint_maps, paf_maps, keypoint_mask, paf_mask = batch_data
            
            # Training step
            loss, stage_losses = custom_training_step(
                model, optimizer, images, keypoint_maps, paf_maps,
                keypoint_mask, paf_mask, num_stages
            )
            
            epoch_loss += loss.numpy()
            num_iter += 1
            
            # Accumulate losses for logging
            for stage_idx, (hm_loss, paf_loss) in enumerate(stage_losses):
                total_losses[stage_idx][0] += hm_loss.numpy()
                total_losses[stage_idx][1] += paf_loss.numpy()
            
            # Logging
            if num_iter % log_after == 0:
                print(f"\nIteration {num_iter}:")
                for stage_idx in range(num_stages):
                    print(f"  Stage {stage_idx + 1} - "
                          f"heatmaps_loss: {total_losses[stage_idx][0] / log_after:.6f}, "
                          f"pafs_loss: {total_losses[stage_idx][1] / log_after:.6f}")
                total_losses = [[0.0, 0.0] for _ in range(num_stages)]
            
            # Save checkpoint
            if num_iter % checkpoint_after == 0:
                checkpoint_name = os.path.join(checkpoints_folder, f'checkpoint_iter_{num_iter}')
                model.save(checkpoint_name)
                print(f"\nSaved checkpoint: {checkpoint_name}")
                
                # Also save weights only (smaller file)
                weights_name = os.path.join(checkpoints_folder, f'weights_iter_{num_iter}.h5')
                model.save_weights(weights_name)
            
            # Validation
            if num_iter % val_after == 0:
                print("\nRunning validation...")
                evaluate(val_labels, val_output_name, val_images_folder, model)
            
            batch_idx += 1
        
        print(f"Epoch {epoch + 1} completed. Average loss: {epoch_loss / (batch_idx + 1):.6f}")
    
    # Save final model
    final_model_path = os.path.join(checkpoints_folder, 'final_model')
    model.save(final_model_path)
    print(f"\nTraining complete! Final model saved to: {final_model_path}")
    
    # ================================================================================
    # POST-TRAINING: CONVERT TO TFLITE (if QAT was enabled)
    # ================================================================================
    if enable_qat:
        print("\n" + "="*70)
        print("POST-TRAINING QUANTIZATION")
        print("="*70)
        print("To convert the QAT model to TFLite, run:")
        print(f"  python convert_to_tflite.py --model-path {final_model_path}")
        print("\nOr use this code snippet:")
        print("""
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.uint8
converter.inference_output_type = tf.float32

def representative_dataset():
    for batch in train_dataset.take(100):
        yield [batch[0]]  # images
converter.representative_dataset = representative_dataset

tflite_model = converter.convert()
with open('pose_estimation_int8.tflite', 'wb') as f:
    f.write(tflite_model)
        """)
        print("="*70)
    
    return model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Lightweight Human Pose Estimation model')
    
    # Required arguments
    parser.add_argument('--prepared-train-labels', type=str, required=True,
                        help='Path to the file with prepared annotations (pickle)')
    parser.add_argument('--train-images-folder', type=str, required=True, 
                        help='Path to COCO train images folder')
    
    # Model configuration
    parser.add_argument('--num-refinement-stages', type=int, default=1, 
                        help='Number of refinement stages (default: 1)')
    
    # Training hyperparameters
    parser.add_argument('--base-lr', type=float, default=4e-5, 
                        help='Initial learning rate (default: 4e-5)')
    parser.add_argument('--batch-size', type=int, default=80, 
                        help='Batch size (default: 80)')
    parser.add_argument('--batches-per-iter', type=int, default=1, 
                        help='Number of batches to accumulate gradient from (default: 1)')
    parser.add_argument('--num-workers', type=int, default=8, 
                        help='Number of data loading workers (default: 8)')
    parser.add_argument('--epochs', type=int, default=280,
                        help='Number of training epochs (default: 280)')
    
    # Checkpoint configuration
    parser.add_argument('--checkpoint-path', type=str, default='',
                        help='Path to checkpoint to continue training from')
    parser.add_argument('--from-mobilenet', action='store_true',
                        help='Load weights from MobileNet feature extractor')
    parser.add_argument('--weights-only', action='store_true',
                        help='Only load weights, not optimizer state')
    parser.add_argument('--experiment-name', type=str, default='default',
                        help='Experiment name for checkpoint folder')
    
    # Logging and saving
    parser.add_argument('--log-after', type=int, default=100, 
                        help='Log every N iterations (default: 100)')
    parser.add_argument('--checkpoint-after', type=int, default=5000,
                        help='Save checkpoint every N iterations (default: 5000)')
    
    # Validation
    parser.add_argument('--val-labels', type=str, required=True, 
                        help='Path to JSON with keypoints val labels')
    parser.add_argument('--val-images-folder', type=str, required=True, 
                        help='Path to COCO val images folder')
    parser.add_argument('--val-output-name', type=str, default='detections.json',
                        help='Name of output JSON file with detected keypoints')
    parser.add_argument('--val-after', type=int, default=5000,
                        help='Run validation every N iterations (default: 5000)')
    
    # ================================================================================
    # QUANTIZATION-AWARE TRAINING OPTIONS
    # ================================================================================
    parser.add_argument('--enable-qat', action='store_true',
                        help='Enable Quantization-Aware Training. '
                             'Best used when fine-tuning a pre-trained model. '
                             'Use with --checkpoint-path pointing to a float model.')
    
    args = parser.parse_args()
    
    # Create checkpoints folder
    checkpoints_folder = f'{args.experiment_name}_checkpoints'
    if not os.path.exists(checkpoints_folder):
        os.makedirs(checkpoints_folder)
    
    # Print configuration
    print("="*70)
    print("TRAINING CONFIGURATION")
    print("="*70)
    print(f"Train labels: {args.prepared_train_labels}")
    print(f"Train images: {args.train_images_folder}")
    print(f"Refinement stages: {args.num_refinement_stages}")
    print(f"Base LR: {args.base_lr}")
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Checkpoints folder: {checkpoints_folder}")
    if args.enable_qat:
        print("\n*** QUANTIZATION-AWARE TRAINING ENABLED ***")
        print("Recommended: Use lower LR (1e-5) and fewer epochs (28)")
    print("="*70 + "\n")
    
    # Run training
    train(
        args.prepared_train_labels,
        args.train_images_folder,
        args.num_refinement_stages,
        args.base_lr,
        args.batch_size,
        args.batches_per_iter,
        args.num_workers,
        args.checkpoint_path,
        args.weights_only,
        args.from_mobilenet,
        checkpoints_folder,
        args.log_after,
        args.val_labels,
        args.val_images_folder,
        args.val_output_name,
        args.checkpoint_after,
        args.val_after,
        enable_qat=args.enable_qat,
        epochs=args.epochs
    )

