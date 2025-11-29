"""
Validation/Evaluation script for Lightweight Human Pose Estimation - TensorFlow

This script evaluates the trained model on the COCO validation set using the
standard COCO keypoint evaluation metrics.

Usage:
    python val.py --labels <path_to_val_annotations.json> \\
                  --images-folder <path_to_val_images> \\
                  --checkpoint-path <path_to_model>
"""

import argparse
import cv2
import json
import math
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

import tensorflow as tf

from datasets.coco import CocoValDataset
from models.with_mobilenet import PoseEstimationWithMobileNet, create_model


def run_coco_eval(gt_file_path, dt_file_path):
    """
    Run COCO evaluation for keypoint detection.
    
    Args:
        gt_file_path: Path to ground truth annotations
        dt_file_path: Path to detection results
    """
    annotation_type = 'keypoints'
    print(f'Running test for {annotation_type} results.')
    
    coco_gt = COCO(gt_file_path)
    coco_dt = coco_gt.loadRes(dt_file_path)
    
    result = COCOeval(coco_gt, coco_dt, annotation_type)
    result.evaluate()
    result.accumulate()
    result.summarize()


def normalize(img, img_mean, img_scale):
    """Normalize image for inference."""
    img = np.array(img, dtype=np.float32)
    img = (img - img_mean) * img_scale
    return img


def pad_width(img, stride, pad_value, min_dims):
    """Pad image to be divisible by stride."""
    h, w, _ = img.shape
    h = min(min_dims[0], h)
    min_dims[0] = math.ceil(min_dims[0] / float(stride)) * stride
    min_dims[1] = max(min_dims[1], w)
    min_dims[1] = math.ceil(min_dims[1] / float(stride)) * stride
    
    pad = []
    pad.append(int(math.floor((min_dims[0] - h) / 2.0)))
    pad.append(int(math.floor((min_dims[1] - w) / 2.0)))
    pad.append(int(min_dims[0] - h - pad[0]))
    pad.append(int(min_dims[1] - w - pad[1]))
    
    padded_img = cv2.copyMakeBorder(img, pad[0], pad[2], pad[1], pad[3],
                                    cv2.BORDER_CONSTANT, value=pad_value)
    return padded_img, pad


def extract_keypoints(heatmap, all_keypoints, total_keypoint_num):
    """
    Extract keypoints from heatmap using peak detection.
    
    Args:
        heatmap: Single channel heatmap for one keypoint type
        all_keypoints: List to append keypoints to
        total_keypoint_num: Current total keypoint count
        
    Returns:
        Number of keypoints found
    """
    heatmap[heatmap < 0.1] = 0
    heatmap_with_borders = np.pad(heatmap, [(2, 2), (2, 2)], mode='constant')
    heatmap_center = heatmap_with_borders[1:heatmap_with_borders.shape[0]-1, 
                                          1:heatmap_with_borders.shape[1]-1]
    heatmap_left = heatmap_with_borders[1:heatmap_with_borders.shape[0]-1, 
                                        2:heatmap_with_borders.shape[1]]
    heatmap_right = heatmap_with_borders[1:heatmap_with_borders.shape[0]-1, 
                                         0:heatmap_with_borders.shape[1]-2]
    heatmap_up = heatmap_with_borders[2:heatmap_with_borders.shape[0], 
                                      1:heatmap_with_borders.shape[1]-1]
    heatmap_down = heatmap_with_borders[0:heatmap_with_borders.shape[0]-2, 
                                        1:heatmap_with_borders.shape[1]-1]
    
    peaks_binary = np.logical_and.reduce((
        heatmap_center > heatmap_left,
        heatmap_center > heatmap_right,
        heatmap_center > heatmap_up,
        heatmap_center > heatmap_down,
        heatmap_center > 0.1
    ))
    
    peaks = list(zip(np.nonzero(peaks_binary)[1], np.nonzero(peaks_binary)[0]))
    peaks_with_score = [peak + (heatmap[peak[1], peak[0]],) for peak in peaks]
    
    keypoints = []
    for idx, peak in enumerate(peaks_with_score):
        keypoint = (peak[0], peak[1], peak[2], total_keypoint_num + idx)
        keypoints.append(keypoint)
    
    all_keypoints.append(keypoints)
    return len(keypoints)


def group_keypoints(all_keypoints_by_type, pafs, pose_entry_size=20):
    """
    Group keypoints into poses using Part Affinity Fields.
    
    This is a simplified version - for production, use the full grouping algorithm.
    """
    # Simplified: just return all keypoints as potential poses
    all_keypoints = np.zeros((0, 4), dtype=np.float32)
    for keypoints in all_keypoints_by_type:
        for kp in keypoints:
            all_keypoints = np.vstack([all_keypoints, np.array(kp).reshape(1, 4)])
    
    # Create simple pose entries (one per detected keypoint cluster)
    pose_entries = []
    if len(all_keypoints) > 0:
        # Simple pose entry with all detected keypoints
        pose_entry = np.ones(pose_entry_size) * -1
        for kp_idx, kp in enumerate(all_keypoints):
            if kp_idx < 18:  # Only 18 keypoint types
                pose_entry[kp_idx] = kp_idx
        pose_entry[-2] = 1.0  # score
        pose_entry[-1] = len(all_keypoints)  # count
        pose_entries.append(pose_entry)
    
    return pose_entries, all_keypoints


def convert_to_coco_format(pose_entries, all_keypoints):
    """Convert detected poses to COCO format."""
    coco_keypoints = []
    scores = []
    
    for n in range(len(pose_entries)):
        if len(pose_entries[n]) == 0:
            continue
            
        keypoints = [0] * 17 * 3
        to_coco_map = [0, -1, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3]
        person_score = pose_entries[n][-2]
        position_id = -1
        
        for keypoint_id in pose_entries[n][:-2]:
            position_id += 1
            if position_id == 1:  # no 'neck' in COCO
                continue
                
            cx, cy, score, visibility = 0, 0, 0, 0
            if keypoint_id != -1 and int(keypoint_id) < len(all_keypoints):
                cx, cy, score = all_keypoints[int(keypoint_id), 0:3]
                cx = cx + 0.5
                cy = cy + 0.5
                visibility = 1
                
            if to_coco_map[position_id] >= 0:
                keypoints[to_coco_map[position_id] * 3 + 0] = cx
                keypoints[to_coco_map[position_id] * 3 + 1] = cy
                keypoints[to_coco_map[position_id] * 3 + 2] = visibility
                
        coco_keypoints.append(keypoints)
        scores.append(person_score * max(0, (pose_entries[n][-1] - 1)))
        
    return coco_keypoints, scores


def infer(model, img, scales, base_height, stride, pad_value=(0, 0, 0), 
          img_mean=(128, 128, 128), img_scale=1/256):
    """
    Run inference on an image at multiple scales.
    
    Args:
        model: TensorFlow model
        img: Input image (BGR, uint8)
        scales: List of scales to run inference at
        base_height: Base height for scaling
        stride: Network output stride
        pad_value: Padding value for image borders
        img_mean: Mean for normalization
        img_scale: Scale for normalization
        
    Returns:
        avg_heatmaps: Averaged heatmaps across scales
        avg_pafs: Averaged PAFs across scales
    """
    normed_img = normalize(img, img_mean, img_scale)
    height, width, _ = normed_img.shape
    scales_ratios = [scale * base_height / float(height) for scale in scales]
    avg_heatmaps = np.zeros((height, width, 19), dtype=np.float32)
    avg_pafs = np.zeros((height, width, 38), dtype=np.float32)
    
    for ratio in scales_ratios:
        scaled_img = cv2.resize(normed_img, (0, 0), fx=ratio, fy=ratio, 
                                interpolation=cv2.INTER_CUBIC)
        min_dims = [base_height, max(scaled_img.shape[1], base_height)]
        padded_img, pad = pad_width(scaled_img, stride, pad_value, min_dims)
        
        # TensorFlow expects (batch, height, width, channels)
        tensor_img = np.expand_dims(padded_img, axis=0).astype(np.float32)
        stages_output = model(tensor_img, training=False)
        
        # Get last stage outputs
        stage2_heatmaps = stages_output[-2].numpy()
        heatmaps = stage2_heatmaps[0]  # Remove batch dimension
        heatmaps = cv2.resize(heatmaps, (0, 0), fx=stride, fy=stride, 
                              interpolation=cv2.INTER_CUBIC)
        heatmaps = heatmaps[pad[0]:heatmaps.shape[0] - pad[2], 
                           pad[1]:heatmaps.shape[1] - pad[3], :]
        heatmaps = cv2.resize(heatmaps, (width, height), interpolation=cv2.INTER_CUBIC)
        avg_heatmaps = avg_heatmaps + heatmaps / len(scales_ratios)
        
        stage2_pafs = stages_output[-1].numpy()
        pafs = stage2_pafs[0]  # Remove batch dimension
        pafs = cv2.resize(pafs, (0, 0), fx=stride, fy=stride, 
                          interpolation=cv2.INTER_CUBIC)
        pafs = pafs[pad[0]:pafs.shape[0] - pad[2], 
                   pad[1]:pafs.shape[1] - pad[3], :]
        pafs = cv2.resize(pafs, (width, height), interpolation=cv2.INTER_CUBIC)
        avg_pafs = avg_pafs + pafs / len(scales_ratios)
    
    return avg_heatmaps, avg_pafs


def evaluate(labels, output_name, images_folder, model, multiscale=False, visualize=False):
    """
    Evaluate the model on the COCO validation set.
    
    Args:
        labels: Path to COCO annotation JSON file
        output_name: Output file name for detections
        images_folder: Path to images folder
        model: TensorFlow model to evaluate
        multiscale: Whether to use multi-scale inference
        visualize: Whether to visualize detections
    """
    base_height = 368
    scales = [1]
    if multiscale:
        scales = [0.5, 1.0, 1.5, 2.0]
    stride = 8
    
    dataset = CocoValDataset(labels, images_folder)
    coco_result = []
    
    print(f"Evaluating on {len(dataset)} images...")
    
    for idx in range(len(dataset)):
        if idx % 100 == 0:
            print(f"Processing image {idx}/{len(dataset)}")
            
        sample = dataset[idx]
        file_name = sample['file_name']
        img = sample['img']
        
        if img is None:
            print(f"Warning: Could not load image {file_name}")
            continue
        
        avg_heatmaps, avg_pafs = infer(model, img, scales, base_height, stride)
        
        total_keypoints_num = 0
        all_keypoints_by_type = []
        for kpt_idx in range(18):  # 19th is background
            total_keypoints_num += extract_keypoints(
                avg_heatmaps[:, :, kpt_idx], all_keypoints_by_type, total_keypoints_num
            )
        
        pose_entries, all_keypoints = group_keypoints(all_keypoints_by_type, avg_pafs)
        
        coco_keypoints, scores = convert_to_coco_format(pose_entries, all_keypoints)
        
        image_id = int(file_name[0:file_name.rfind('.')])
        for idx_kp in range(len(coco_keypoints)):
            coco_result.append({
                'image_id': image_id,
                'category_id': 1,  # person
                'keypoints': coco_keypoints[idx_kp],
                'score': scores[idx_kp]
            })
        
        if visualize:
            for keypoints in coco_keypoints:
                for kp_idx in range(len(keypoints) // 3):
                    cv2.circle(img, (int(keypoints[kp_idx * 3]), 
                                    int(keypoints[kp_idx * 3 + 1])),
                              3, (255, 0, 255), -1)
            cv2.imshow('keypoints', img)
            key = cv2.waitKey()
            if key == 27:  # esc
                return
    
    with open(output_name, 'w') as f:
        json.dump(coco_result, f, indent=4)
    
    print(f"Saved detections to {output_name}")
    run_coco_eval(labels, output_name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate pose estimation model')
    parser.add_argument('--labels', type=str, required=True, 
                        help='Path to JSON with keypoints val labels')
    parser.add_argument('--output-name', type=str, default='detections.json',
                        help='Name of output JSON file with detected keypoints')
    parser.add_argument('--images-folder', type=str, required=True, 
                        help='Path to COCO val images folder')
    parser.add_argument('--checkpoint-path', type=str, required=True, 
                        help='Path to the model checkpoint')
    parser.add_argument('--multiscale', action='store_true', 
                        help='Use multi-scale inference')
    parser.add_argument('--visualize', action='store_true', 
                        help='Visualize keypoint detections')
    parser.add_argument('--num-refinement-stages', type=int, default=1,
                        help='Number of refinement stages in the model')
    
    args = parser.parse_args()
    
    # Create and load model
    print(f"Loading model from: {args.checkpoint_path}")
    
    if args.checkpoint_path.endswith('.h5'):
        # Load weights into new model
        model = create_model(num_refinement_stages=args.num_refinement_stages)
        model.load_weights(args.checkpoint_path)
    elif args.checkpoint_path.endswith('.tflite'):
        # TFLite model - use interpreter
        print("TFLite model detected. Using TFLite interpreter...")
        interpreter = tf.lite.Interpreter(model_path=args.checkpoint_path)
        interpreter.allocate_tensors()
        # For TFLite, you would need a different inference function
        raise NotImplementedError("TFLite inference not yet implemented in this script")
    else:
        # Load SavedModel
        model = tf.keras.models.load_model(args.checkpoint_path)
    
    print("Model loaded successfully!")
    
    # Run evaluation
    evaluate(args.labels, args.output_name, args.images_folder, model, 
             args.multiscale, args.visualize)

