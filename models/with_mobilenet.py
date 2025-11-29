"""
Lightweight Human Pose Estimation Model using MobileNet backbone - TensorFlow Implementation

This module implements the pose estimation network with MobileNet feature extractor.
The architecture follows the original PyTorch implementation with equivalent TensorFlow layers.

================================================================================
QUANTIZATION-AWARE TRAINING (QAT) NOTES:
================================================================================

To enable Quantization-Aware Training, you need to:

1. Import the required module:
   import tensorflow_model_optimization as tfmot

2. Apply QAT to the model after building it:
   # Option A: Apply QAT to the entire model
   qat_model = tfmot.quantization.keras.quantize_model(model)
   
   # Option B: Apply QAT to specific layers (more control)
   def apply_quantization_to_dense_and_conv(layer):
       if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
           return tfmot.quantization.keras.quantize_annotate_layer(layer)
       return layer
   
   annotated_model = tf.keras.models.clone_model(
       model,
       clone_function=apply_quantization_to_dense_and_conv
   )
   qat_model = tfmot.quantization.keras.quantize_apply(annotated_model)

3. Compile and train the QAT model normally:
   qat_model.compile(optimizer='adam', loss='mse')
   qat_model.fit(train_data, epochs=fine_tune_epochs)

4. After training, convert to TFLite with quantization:
   converter = tf.lite.TFLiteConverter.from_keras_model(qat_model)
   converter.optimizations = [tf.lite.Optimize.DEFAULT]
   quantized_tflite_model = converter.convert()

Note: QAT typically requires fine-tuning a pre-trained model for best results.
      Start with a floating-point trained model and fine-tune with QAT for 
      a fraction of the original training epochs (e.g., 10-20%).
================================================================================
"""

import tensorflow as tf
from tensorflow.keras import layers, Model


def conv_block(x, out_channels, kernel_size=3, padding='same', use_bn=True, 
               dilation_rate=1, strides=1, use_relu=True, use_bias=True, name_prefix=''):
    """
    Standard convolution block: Conv2D -> BatchNorm (optional) -> ReLU (optional)
    
    # QAT NOTE: When using QAT, this block will automatically have fake quantization
    # nodes inserted after the convolution and before/after activations.
    """
    x = layers.Conv2D(
        out_channels, 
        kernel_size, 
        strides=strides, 
        padding=padding,
        dilation_rate=dilation_rate, 
        use_bias=use_bias,
        name=f'{name_prefix}_conv' if name_prefix else None
    )(x)
    
    if use_bn:
        x = layers.BatchNormalization(name=f'{name_prefix}_bn' if name_prefix else None)(x)
    
    if use_relu:
        x = layers.ReLU(name=f'{name_prefix}_relu' if name_prefix else None)(x)
    
    return x


def conv_dw_block(x, out_channels, kernel_size=3, padding='same', strides=1, 
                  dilation_rate=1, name_prefix=''):
    """
    Depthwise separable convolution block:
    DepthwiseConv2D -> BN -> ReLU -> Conv2D (1x1) -> BN -> ReLU
    
    # QAT NOTE: Depthwise separable convolutions are well-supported by QAT.
    # The fake quantization nodes will be inserted appropriately for both
    # the depthwise and pointwise convolution stages.
    """
    # Depthwise convolution
    x = layers.DepthwiseConv2D(
        kernel_size,
        strides=strides,
        padding=padding,
        dilation_rate=dilation_rate,
        use_bias=False,
        name=f'{name_prefix}_dw_conv' if name_prefix else None
    )(x)
    x = layers.BatchNormalization(name=f'{name_prefix}_dw_bn' if name_prefix else None)(x)
    x = layers.ReLU(name=f'{name_prefix}_dw_relu' if name_prefix else None)(x)
    
    # Pointwise convolution (1x1)
    x = layers.Conv2D(
        out_channels, 
        1, 
        strides=1, 
        padding='same', 
        use_bias=False,
        name=f'{name_prefix}_pw_conv' if name_prefix else None
    )(x)
    x = layers.BatchNormalization(name=f'{name_prefix}_pw_bn' if name_prefix else None)(x)
    x = layers.ReLU(name=f'{name_prefix}_pw_relu' if name_prefix else None)(x)
    
    return x


def conv_dw_no_bn_block(x, out_channels, kernel_size=3, padding='same', strides=1, 
                        dilation_rate=1, name_prefix=''):
    """
    Depthwise separable convolution block without BatchNorm, using ELU activation:
    DepthwiseConv2D -> ELU -> Conv2D (1x1) -> ELU
    
    # QAT NOTE: ELU activations are supported but may require custom quantization
    # configurations. If you encounter issues, consider replacing ELU with ReLU
    # for better quantization compatibility, or use a custom QuantizeConfig.
    """
    # Depthwise convolution
    x = layers.DepthwiseConv2D(
        kernel_size,
        strides=strides,
        padding=padding,
        dilation_rate=dilation_rate,
        use_bias=False,
        name=f'{name_prefix}_dw_conv' if name_prefix else None
    )(x)
    x = layers.ELU(name=f'{name_prefix}_dw_elu' if name_prefix else None)(x)
    
    # Pointwise convolution (1x1)
    x = layers.Conv2D(
        out_channels, 
        1, 
        strides=1, 
        padding='same', 
        use_bias=False,
        name=f'{name_prefix}_pw_conv' if name_prefix else None
    )(x)
    x = layers.ELU(name=f'{name_prefix}_pw_elu' if name_prefix else None)(x)
    
    return x


class Cpm(layers.Layer):
    """
    Convolutional Pose Machine (CPM) module.
    Aligns features and applies trunk processing with residual connection.
    """
    def __init__(self, out_channels, name='cpm'):
        super().__init__(name=name)
        self.out_channels = out_channels
        
    def build(self, input_shape):
        in_channels = input_shape[-1]
        
        # Alignment convolution (1x1)
        self.align = layers.Conv2D(self.out_channels, 1, padding='same', use_bias=True, name='align_conv')
        self.align_relu = layers.ReLU(name='align_relu')
        
        # Trunk: 3 depthwise separable convolutions without BN
        self.trunk_dw1 = layers.DepthwiseConv2D(3, padding='same', use_bias=False, name='trunk_dw1')
        self.trunk_elu1 = layers.ELU(name='trunk_elu1')
        self.trunk_pw1 = layers.Conv2D(self.out_channels, 1, padding='same', use_bias=False, name='trunk_pw1')
        self.trunk_elu1b = layers.ELU(name='trunk_elu1b')
        
        self.trunk_dw2 = layers.DepthwiseConv2D(3, padding='same', use_bias=False, name='trunk_dw2')
        self.trunk_elu2 = layers.ELU(name='trunk_elu2')
        self.trunk_pw2 = layers.Conv2D(self.out_channels, 1, padding='same', use_bias=False, name='trunk_pw2')
        self.trunk_elu2b = layers.ELU(name='trunk_elu2b')
        
        self.trunk_dw3 = layers.DepthwiseConv2D(3, padding='same', use_bias=False, name='trunk_dw3')
        self.trunk_elu3 = layers.ELU(name='trunk_elu3')
        self.trunk_pw3 = layers.Conv2D(self.out_channels, 1, padding='same', use_bias=False, name='trunk_pw3')
        self.trunk_elu3b = layers.ELU(name='trunk_elu3b')
        
        # Final convolution
        self.conv = layers.Conv2D(self.out_channels, 3, padding='same', use_bias=True, name='final_conv')
        self.conv_relu = layers.ReLU(name='final_relu')
        
        super().build(input_shape)
        
    def call(self, x):
        x = self.align(x)
        x = self.align_relu(x)
        
        # Trunk with depthwise separable convolutions
        trunk = self.trunk_dw1(x)
        trunk = self.trunk_elu1(trunk)
        trunk = self.trunk_pw1(trunk)
        trunk = self.trunk_elu1b(trunk)
        
        trunk = self.trunk_dw2(trunk)
        trunk = self.trunk_elu2(trunk)
        trunk = self.trunk_pw2(trunk)
        trunk = self.trunk_elu2b(trunk)
        
        trunk = self.trunk_dw3(trunk)
        trunk = self.trunk_elu3(trunk)
        trunk = self.trunk_pw3(trunk)
        trunk = self.trunk_elu3b(trunk)
        
        # Residual connection and final conv
        x = x + trunk
        x = self.conv(x)
        x = self.conv_relu(x)
        
        return x


class InitialStage(layers.Layer):
    """
    Initial stage of the pose estimation network.
    Outputs heatmaps and PAFs (Part Affinity Fields).
    """
    def __init__(self, num_channels, num_heatmaps, num_pafs, name='initial_stage'):
        super().__init__(name=name)
        self.num_channels = num_channels
        self.num_heatmaps = num_heatmaps
        self.num_pafs = num_pafs
        
    def build(self, input_shape):
        # Trunk: 3 conv layers
        self.trunk_conv1 = layers.Conv2D(self.num_channels, 3, padding='same', use_bias=True, name='trunk_conv1')
        self.trunk_relu1 = layers.ReLU(name='trunk_relu1')
        self.trunk_conv2 = layers.Conv2D(self.num_channels, 3, padding='same', use_bias=True, name='trunk_conv2')
        self.trunk_relu2 = layers.ReLU(name='trunk_relu2')
        self.trunk_conv3 = layers.Conv2D(self.num_channels, 3, padding='same', use_bias=True, name='trunk_conv3')
        self.trunk_relu3 = layers.ReLU(name='trunk_relu3')
        
        # Heatmaps head
        self.heatmaps_conv1 = layers.Conv2D(512, 1, padding='same', use_bias=True, name='heatmaps_conv1')
        self.heatmaps_relu1 = layers.ReLU(name='heatmaps_relu1')
        self.heatmaps_conv2 = layers.Conv2D(self.num_heatmaps, 1, padding='same', use_bias=True, name='heatmaps_conv2')
        
        # PAFs head
        self.pafs_conv1 = layers.Conv2D(512, 1, padding='same', use_bias=True, name='pafs_conv1')
        self.pafs_relu1 = layers.ReLU(name='pafs_relu1')
        self.pafs_conv2 = layers.Conv2D(self.num_pafs, 1, padding='same', use_bias=True, name='pafs_conv2')
        
        super().build(input_shape)
        
    def call(self, x):
        # Trunk
        trunk = self.trunk_conv1(x)
        trunk = self.trunk_relu1(trunk)
        trunk = self.trunk_conv2(trunk)
        trunk = self.trunk_relu2(trunk)
        trunk = self.trunk_conv3(trunk)
        trunk = self.trunk_relu3(trunk)
        
        # Heatmaps
        heatmaps = self.heatmaps_conv1(trunk)
        heatmaps = self.heatmaps_relu1(heatmaps)
        heatmaps = self.heatmaps_conv2(heatmaps)
        
        # PAFs
        pafs = self.pafs_conv1(trunk)
        pafs = self.pafs_relu1(pafs)
        pafs = self.pafs_conv2(pafs)
        
        return heatmaps, pafs


class RefinementStageBlock(layers.Layer):
    """
    Building block for the refinement stage with residual connection.
    """
    def __init__(self, out_channels, name='refinement_block'):
        super().__init__(name=name)
        self.out_channels = out_channels
        
    def build(self, input_shape):
        in_channels = input_shape[-1]
        
        # Initial 1x1 conv to project to out_channels
        self.initial_conv = layers.Conv2D(self.out_channels, 1, padding='same', use_bias=True, name='initial_conv')
        self.initial_relu = layers.ReLU(name='initial_relu')
        
        # Trunk: 2 conv layers (second with dilation)
        self.trunk_conv1 = layers.Conv2D(self.out_channels, 3, padding='same', use_bias=True, name='trunk_conv1')
        self.trunk_bn1 = layers.BatchNormalization(name='trunk_bn1')
        self.trunk_relu1 = layers.ReLU(name='trunk_relu1')
        
        self.trunk_conv2 = layers.Conv2D(self.out_channels, 3, padding='same', dilation_rate=2, use_bias=True, name='trunk_conv2')
        self.trunk_bn2 = layers.BatchNormalization(name='trunk_bn2')
        self.trunk_relu2 = layers.ReLU(name='trunk_relu2')
        
        super().build(input_shape)
        
    def call(self, x):
        # Initial features
        initial = self.initial_conv(x)
        initial = self.initial_relu(initial)
        
        # Trunk
        trunk = self.trunk_conv1(initial)
        trunk = self.trunk_bn1(trunk)
        trunk = self.trunk_relu1(trunk)
        
        trunk = self.trunk_conv2(trunk)
        trunk = self.trunk_bn2(trunk)
        trunk = self.trunk_relu2(trunk)
        
        # Residual connection
        return initial + trunk


class RefinementStage(layers.Layer):
    """
    Refinement stage that takes features + previous heatmaps + previous PAFs
    and outputs refined heatmaps and PAFs.
    """
    def __init__(self, out_channels, num_heatmaps, num_pafs, name='refinement_stage'):
        super().__init__(name=name)
        self.out_channels = out_channels
        self.num_heatmaps = num_heatmaps
        self.num_pafs = num_pafs
        
    def build(self, input_shape):
        # Trunk: 5 refinement blocks
        self.blocks = [
            RefinementStageBlock(self.out_channels, name=f'block_{i}')
            for i in range(5)
        ]
        
        # Heatmaps head
        self.heatmaps_conv1 = layers.Conv2D(self.out_channels, 1, padding='same', use_bias=True, name='heatmaps_conv1')
        self.heatmaps_relu1 = layers.ReLU(name='heatmaps_relu1')
        self.heatmaps_conv2 = layers.Conv2D(self.num_heatmaps, 1, padding='same', use_bias=True, name='heatmaps_conv2')
        
        # PAFs head
        self.pafs_conv1 = layers.Conv2D(self.out_channels, 1, padding='same', use_bias=True, name='pafs_conv1')
        self.pafs_relu1 = layers.ReLU(name='pafs_relu1')
        self.pafs_conv2 = layers.Conv2D(self.num_pafs, 1, padding='same', use_bias=True, name='pafs_conv2')
        
        super().build(input_shape)
        
    def call(self, x):
        # Trunk
        trunk = x
        for block in self.blocks:
            trunk = block(trunk)
        
        # Heatmaps
        heatmaps = self.heatmaps_conv1(trunk)
        heatmaps = self.heatmaps_relu1(heatmaps)
        heatmaps = self.heatmaps_conv2(heatmaps)
        
        # PAFs
        pafs = self.pafs_conv1(trunk)
        pafs = self.pafs_relu1(pafs)
        pafs = self.pafs_conv2(pafs)
        
        return heatmaps, pafs


class PoseEstimationWithMobileNet(Model):
    """
    Lightweight Human Pose Estimation model with MobileNet backbone.
    
    Args:
        num_refinement_stages: Number of refinement stages (default: 1)
        num_channels: Number of channels in CPM and stages (default: 128)
        num_heatmaps: Number of keypoint heatmaps (default: 19, 18 keypoints + 1 background)
        num_pafs: Number of Part Affinity Field channels (default: 38, 19 connections * 2)
    
    ================================================================================
    QUANTIZATION-AWARE TRAINING EXAMPLE:
    ================================================================================
    
    # Build and train the model normally first:
    model = PoseEstimationWithMobileNet(num_refinement_stages=1)
    model.compile(optimizer='adam', loss='mse')
    model.fit(train_dataset, epochs=280)
    model.save('float_model')
    
    # Then apply QAT for fine-tuning:
    import tensorflow_model_optimization as tfmot
    
    # Load the pre-trained model
    float_model = tf.keras.models.load_model('float_model')
    
    # Apply quantization-aware training
    qat_model = tfmot.quantization.keras.quantize_model(float_model)
    
    # Compile with a lower learning rate for fine-tuning
    qat_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss='mse'
    )
    
    # Fine-tune for a fraction of original epochs
    qat_model.fit(train_dataset, epochs=28)  # ~10% of original epochs
    
    # Convert to TFLite with full integer quantization
    converter = tf.lite.TFLiteConverter.from_keras_model(qat_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.int8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.float32
    
    # Representative dataset for calibration
    def representative_dataset():
        for data in calibration_dataset.take(100):
            yield [data]
    converter.representative_dataset = representative_dataset
    
    quantized_tflite_model = converter.convert()
    
    with open('pose_estimation_int8.tflite', 'wb') as f:
        f.write(quantized_tflite_model)
    ================================================================================
    """
    
    def __init__(self, num_refinement_stages=1, num_channels=128, 
                 num_heatmaps=19, num_pafs=38, name='pose_estimation'):
        super().__init__(name=name)
        
        self.num_refinement_stages = num_refinement_stages
        self.num_channels = num_channels
        self.num_heatmaps = num_heatmaps
        self.num_pafs = num_pafs
        
        # MobileNet backbone
        # Note: TensorFlow uses channels_last format (NHWC) by default
        self.backbone_layers = []
        
        # CPM module
        self.cpm = Cpm(num_channels, name='cpm')
        
        # Initial stage
        self.initial_stage = InitialStage(num_channels, num_heatmaps, num_pafs, name='initial_stage')
        
        # Refinement stages
        self.refinement_stages = [
            RefinementStage(num_channels, num_heatmaps, num_pafs, name=f'refinement_stage_{i}')
            for i in range(num_refinement_stages)
        ]
        
    def build(self, input_shape):
        # Build MobileNet backbone layers
        # Conv 3->32, stride 2
        self.backbone_conv1 = layers.Conv2D(32, 3, strides=2, padding='same', use_bias=False, name='backbone_conv1')
        self.backbone_bn1 = layers.BatchNormalization(name='backbone_bn1')
        self.backbone_relu1 = layers.ReLU(name='backbone_relu1')
        
        # Depthwise separable convolution blocks
        # conv_dw(32, 64)
        self.backbone_dw1_dw = layers.DepthwiseConv2D(3, padding='same', use_bias=False, name='backbone_dw1_dw')
        self.backbone_dw1_bn1 = layers.BatchNormalization(name='backbone_dw1_bn1')
        self.backbone_dw1_relu1 = layers.ReLU(name='backbone_dw1_relu1')
        self.backbone_dw1_pw = layers.Conv2D(64, 1, padding='same', use_bias=False, name='backbone_dw1_pw')
        self.backbone_dw1_bn2 = layers.BatchNormalization(name='backbone_dw1_bn2')
        self.backbone_dw1_relu2 = layers.ReLU(name='backbone_dw1_relu2')
        
        # conv_dw(64, 128, stride=2)
        self.backbone_dw2_dw = layers.DepthwiseConv2D(3, strides=2, padding='same', use_bias=False, name='backbone_dw2_dw')
        self.backbone_dw2_bn1 = layers.BatchNormalization(name='backbone_dw2_bn1')
        self.backbone_dw2_relu1 = layers.ReLU(name='backbone_dw2_relu1')
        self.backbone_dw2_pw = layers.Conv2D(128, 1, padding='same', use_bias=False, name='backbone_dw2_pw')
        self.backbone_dw2_bn2 = layers.BatchNormalization(name='backbone_dw2_bn2')
        self.backbone_dw2_relu2 = layers.ReLU(name='backbone_dw2_relu2')
        
        # conv_dw(128, 128)
        self.backbone_dw3_dw = layers.DepthwiseConv2D(3, padding='same', use_bias=False, name='backbone_dw3_dw')
        self.backbone_dw3_bn1 = layers.BatchNormalization(name='backbone_dw3_bn1')
        self.backbone_dw3_relu1 = layers.ReLU(name='backbone_dw3_relu1')
        self.backbone_dw3_pw = layers.Conv2D(128, 1, padding='same', use_bias=False, name='backbone_dw3_pw')
        self.backbone_dw3_bn2 = layers.BatchNormalization(name='backbone_dw3_bn2')
        self.backbone_dw3_relu2 = layers.ReLU(name='backbone_dw3_relu2')
        
        # conv_dw(128, 256, stride=2)
        self.backbone_dw4_dw = layers.DepthwiseConv2D(3, strides=2, padding='same', use_bias=False, name='backbone_dw4_dw')
        self.backbone_dw4_bn1 = layers.BatchNormalization(name='backbone_dw4_bn1')
        self.backbone_dw4_relu1 = layers.ReLU(name='backbone_dw4_relu1')
        self.backbone_dw4_pw = layers.Conv2D(256, 1, padding='same', use_bias=False, name='backbone_dw4_pw')
        self.backbone_dw4_bn2 = layers.BatchNormalization(name='backbone_dw4_bn2')
        self.backbone_dw4_relu2 = layers.ReLU(name='backbone_dw4_relu2')
        
        # conv_dw(256, 256)
        self.backbone_dw5_dw = layers.DepthwiseConv2D(3, padding='same', use_bias=False, name='backbone_dw5_dw')
        self.backbone_dw5_bn1 = layers.BatchNormalization(name='backbone_dw5_bn1')
        self.backbone_dw5_relu1 = layers.ReLU(name='backbone_dw5_relu1')
        self.backbone_dw5_pw = layers.Conv2D(256, 1, padding='same', use_bias=False, name='backbone_dw5_pw')
        self.backbone_dw5_bn2 = layers.BatchNormalization(name='backbone_dw5_bn2')
        self.backbone_dw5_relu2 = layers.ReLU(name='backbone_dw5_relu2')
        
        # conv_dw(256, 512) - conv4_2
        self.backbone_dw6_dw = layers.DepthwiseConv2D(3, padding='same', use_bias=False, name='backbone_dw6_dw')
        self.backbone_dw6_bn1 = layers.BatchNormalization(name='backbone_dw6_bn1')
        self.backbone_dw6_relu1 = layers.ReLU(name='backbone_dw6_relu1')
        self.backbone_dw6_pw = layers.Conv2D(512, 1, padding='same', use_bias=False, name='backbone_dw6_pw')
        self.backbone_dw6_bn2 = layers.BatchNormalization(name='backbone_dw6_bn2')
        self.backbone_dw6_relu2 = layers.ReLU(name='backbone_dw6_relu2')
        
        # conv_dw(512, 512, dilation=2)
        self.backbone_dw7_dw = layers.DepthwiseConv2D(3, padding='same', dilation_rate=2, use_bias=False, name='backbone_dw7_dw')
        self.backbone_dw7_bn1 = layers.BatchNormalization(name='backbone_dw7_bn1')
        self.backbone_dw7_relu1 = layers.ReLU(name='backbone_dw7_relu1')
        self.backbone_dw7_pw = layers.Conv2D(512, 1, padding='same', use_bias=False, name='backbone_dw7_pw')
        self.backbone_dw7_bn2 = layers.BatchNormalization(name='backbone_dw7_bn2')
        self.backbone_dw7_relu2 = layers.ReLU(name='backbone_dw7_relu2')
        
        # conv_dw(512, 512) x4
        self.backbone_dw8_dw = layers.DepthwiseConv2D(3, padding='same', use_bias=False, name='backbone_dw8_dw')
        self.backbone_dw8_bn1 = layers.BatchNormalization(name='backbone_dw8_bn1')
        self.backbone_dw8_relu1 = layers.ReLU(name='backbone_dw8_relu1')
        self.backbone_dw8_pw = layers.Conv2D(512, 1, padding='same', use_bias=False, name='backbone_dw8_pw')
        self.backbone_dw8_bn2 = layers.BatchNormalization(name='backbone_dw8_bn2')
        self.backbone_dw8_relu2 = layers.ReLU(name='backbone_dw8_relu2')
        
        self.backbone_dw9_dw = layers.DepthwiseConv2D(3, padding='same', use_bias=False, name='backbone_dw9_dw')
        self.backbone_dw9_bn1 = layers.BatchNormalization(name='backbone_dw9_bn1')
        self.backbone_dw9_relu1 = layers.ReLU(name='backbone_dw9_relu1')
        self.backbone_dw9_pw = layers.Conv2D(512, 1, padding='same', use_bias=False, name='backbone_dw9_pw')
        self.backbone_dw9_bn2 = layers.BatchNormalization(name='backbone_dw9_bn2')
        self.backbone_dw9_relu2 = layers.ReLU(name='backbone_dw9_relu2')
        
        self.backbone_dw10_dw = layers.DepthwiseConv2D(3, padding='same', use_bias=False, name='backbone_dw10_dw')
        self.backbone_dw10_bn1 = layers.BatchNormalization(name='backbone_dw10_bn1')
        self.backbone_dw10_relu1 = layers.ReLU(name='backbone_dw10_relu1')
        self.backbone_dw10_pw = layers.Conv2D(512, 1, padding='same', use_bias=False, name='backbone_dw10_pw')
        self.backbone_dw10_bn2 = layers.BatchNormalization(name='backbone_dw10_bn2')
        self.backbone_dw10_relu2 = layers.ReLU(name='backbone_dw10_relu2')
        
        self.backbone_dw11_dw = layers.DepthwiseConv2D(3, padding='same', use_bias=False, name='backbone_dw11_dw')
        self.backbone_dw11_bn1 = layers.BatchNormalization(name='backbone_dw11_bn1')
        self.backbone_dw11_relu1 = layers.ReLU(name='backbone_dw11_relu1')
        self.backbone_dw11_pw = layers.Conv2D(512, 1, padding='same', use_bias=False, name='backbone_dw11_pw')
        self.backbone_dw11_bn2 = layers.BatchNormalization(name='backbone_dw11_bn2')
        self.backbone_dw11_relu2 = layers.ReLU(name='backbone_dw11_relu2')
        
        super().build(input_shape)
        
    def call(self, x, training=None):
        # Backbone forward pass
        # Initial conv
        x = self.backbone_conv1(x)
        x = self.backbone_bn1(x, training=training)
        x = self.backbone_relu1(x)
        
        # DW block 1: 32->64
        x = self.backbone_dw1_dw(x)
        x = self.backbone_dw1_bn1(x, training=training)
        x = self.backbone_dw1_relu1(x)
        x = self.backbone_dw1_pw(x)
        x = self.backbone_dw1_bn2(x, training=training)
        x = self.backbone_dw1_relu2(x)
        
        # DW block 2: 64->128, stride=2
        x = self.backbone_dw2_dw(x)
        x = self.backbone_dw2_bn1(x, training=training)
        x = self.backbone_dw2_relu1(x)
        x = self.backbone_dw2_pw(x)
        x = self.backbone_dw2_bn2(x, training=training)
        x = self.backbone_dw2_relu2(x)
        
        # DW block 3: 128->128
        x = self.backbone_dw3_dw(x)
        x = self.backbone_dw3_bn1(x, training=training)
        x = self.backbone_dw3_relu1(x)
        x = self.backbone_dw3_pw(x)
        x = self.backbone_dw3_bn2(x, training=training)
        x = self.backbone_dw3_relu2(x)
        
        # DW block 4: 128->256, stride=2
        x = self.backbone_dw4_dw(x)
        x = self.backbone_dw4_bn1(x, training=training)
        x = self.backbone_dw4_relu1(x)
        x = self.backbone_dw4_pw(x)
        x = self.backbone_dw4_bn2(x, training=training)
        x = self.backbone_dw4_relu2(x)
        
        # DW block 5: 256->256
        x = self.backbone_dw5_dw(x)
        x = self.backbone_dw5_bn1(x, training=training)
        x = self.backbone_dw5_relu1(x)
        x = self.backbone_dw5_pw(x)
        x = self.backbone_dw5_bn2(x, training=training)
        x = self.backbone_dw5_relu2(x)
        
        # DW block 6: 256->512 (conv4_2)
        x = self.backbone_dw6_dw(x)
        x = self.backbone_dw6_bn1(x, training=training)
        x = self.backbone_dw6_relu1(x)
        x = self.backbone_dw6_pw(x)
        x = self.backbone_dw6_bn2(x, training=training)
        x = self.backbone_dw6_relu2(x)
        
        # DW block 7: 512->512, dilation=2
        x = self.backbone_dw7_dw(x)
        x = self.backbone_dw7_bn1(x, training=training)
        x = self.backbone_dw7_relu1(x)
        x = self.backbone_dw7_pw(x)
        x = self.backbone_dw7_bn2(x, training=training)
        x = self.backbone_dw7_relu2(x)
        
        # DW blocks 8-11: 512->512
        x = self.backbone_dw8_dw(x)
        x = self.backbone_dw8_bn1(x, training=training)
        x = self.backbone_dw8_relu1(x)
        x = self.backbone_dw8_pw(x)
        x = self.backbone_dw8_bn2(x, training=training)
        x = self.backbone_dw8_relu2(x)
        
        x = self.backbone_dw9_dw(x)
        x = self.backbone_dw9_bn1(x, training=training)
        x = self.backbone_dw9_relu1(x)
        x = self.backbone_dw9_pw(x)
        x = self.backbone_dw9_bn2(x, training=training)
        x = self.backbone_dw9_relu2(x)
        
        x = self.backbone_dw10_dw(x)
        x = self.backbone_dw10_bn1(x, training=training)
        x = self.backbone_dw10_relu1(x)
        x = self.backbone_dw10_pw(x)
        x = self.backbone_dw10_bn2(x, training=training)
        x = self.backbone_dw10_relu2(x)
        
        x = self.backbone_dw11_dw(x)
        x = self.backbone_dw11_bn1(x, training=training)
        x = self.backbone_dw11_relu1(x)
        x = self.backbone_dw11_pw(x)
        x = self.backbone_dw11_bn2(x, training=training)
        x = self.backbone_dw11_relu2(x)
        
        # CPM
        backbone_features = self.cpm(x)
        
        # Initial stage
        heatmaps, pafs = self.initial_stage(backbone_features)
        stages_output = [heatmaps, pafs]
        
        # Refinement stages
        for refinement_stage in self.refinement_stages:
            # Concatenate backbone features with previous heatmaps and pafs
            combined = tf.concat([backbone_features, stages_output[-2], stages_output[-1]], axis=-1)
            refined_heatmaps, refined_pafs = refinement_stage(combined)
            stages_output.append(refined_heatmaps)
            stages_output.append(refined_pafs)
        
        return stages_output
    
    def get_config(self):
        return {
            'num_refinement_stages': self.num_refinement_stages,
            'num_channels': self.num_channels,
            'num_heatmaps': self.num_heatmaps,
            'num_pafs': self.num_pafs,
        }
    
    @classmethod
    def from_config(cls, config):
        return cls(**config)


def create_model(num_refinement_stages=1, input_shape=(368, 368, 3)):
    """
    Factory function to create and build the model.
    
    Args:
        num_refinement_stages: Number of refinement stages
        input_shape: Input image shape (height, width, channels)
    
    Returns:
        Built PoseEstimationWithMobileNet model
    """
    model = PoseEstimationWithMobileNet(num_refinement_stages=num_refinement_stages)
    model.build((None,) + input_shape)
    return model

