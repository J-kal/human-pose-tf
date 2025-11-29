"""
Loss functions for pose estimation training.

================================================================================
QUANTIZATION-AWARE TRAINING NOTE:
================================================================================

The loss functions themselves do not need modification for QAT. However, when
using QAT, the model will have fake quantization nodes inserted during training
that simulate quantization effects. This helps the model learn to be robust
to quantization errors.

The training process with QAT is essentially the same:
1. Forward pass (with fake quantization nodes in the model)
2. Loss computation (unchanged)
3. Backward pass (gradients flow through fake quant nodes)
4. Weight update

After QAT training, you can convert to a truly quantized model with minimal
accuracy loss.
================================================================================
"""

import tensorflow as tf


def l2_loss(predictions, targets, mask, batch_size):
    """
    Compute masked L2 loss for heatmaps or PAFs.
    
    Args:
        predictions: Predicted heatmaps/PAFs (batch, height, width, channels)
        targets: Ground truth heatmaps/PAFs (batch, height, width, channels)
        mask: Binary mask indicating valid regions (batch, channels, height, width)
        batch_size: Batch size for normalization
        
    Returns:
        Scalar L2 loss value
    """
    # Transpose mask from (batch, channels, height, width) to (batch, height, width, channels)
    mask = tf.transpose(mask, [0, 2, 3, 1])
    
    # Compute masked difference
    loss = (predictions - targets) * mask
    loss = tf.reduce_sum(loss * loss) / 2 / batch_size
    
    return loss


class PoseLoss(tf.keras.losses.Loss):
    """
    Combined loss for pose estimation: heatmaps loss + PAF loss.
    
    This loss is computed for each stage of the network (initial + refinement stages).
    
    Args:
        num_stages: Total number of output stages (1 initial + num_refinement_stages)
        
    ================================================================================
    QUANTIZATION-AWARE TRAINING NOTE:
    ================================================================================
    
    When using QAT, compile the model with this loss as usual:
    
    # For floating-point training:
    model.compile(optimizer=optimizer, loss=PoseLoss(num_stages=2))
    
    # For QAT fine-tuning (same loss, lower learning rate):
    qat_model = tfmot.quantization.keras.quantize_model(model)
    qat_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss=PoseLoss(num_stages=2)
    )
    
    The loss function behavior is identical; QAT affects only the forward pass
    with fake quantization nodes in the model layers.
    ================================================================================
    """
    
    def __init__(self, num_stages=2, **kwargs):
        super().__init__(**kwargs)
        self.num_stages = num_stages
        
    def call(self, y_true, y_pred):
        """
        Compute multi-stage pose estimation loss.
        
        Args:
            y_true: Tuple of (keypoint_maps, paf_maps, keypoint_mask, paf_mask)
                   All tensors have shape (batch, height, width, channels)
            y_pred: List of predicted [heatmaps, pafs] for each stage
                   Length = num_stages * 2
                   
        Returns:
            Total loss summed over all stages
        """
        keypoint_maps, paf_maps, keypoint_mask, paf_mask = y_true
        batch_size = tf.cast(tf.shape(keypoint_maps)[0], tf.float32)
        
        total_loss = 0.0
        
        for stage_idx in range(self.num_stages):
            pred_heatmaps = y_pred[stage_idx * 2]
            pred_pafs = y_pred[stage_idx * 2 + 1]
            
            # Heatmaps loss
            heatmap_loss = l2_loss(pred_heatmaps, keypoint_maps, keypoint_mask, batch_size)
            
            # PAF loss  
            paf_loss = l2_loss(pred_pafs, paf_maps, paf_mask, batch_size)
            
            total_loss += heatmap_loss + paf_loss
            
        return total_loss
    
    def get_config(self):
        config = super().get_config()
        config.update({'num_stages': self.num_stages})
        return config

