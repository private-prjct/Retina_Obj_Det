import torch
import torchvision
from torchvision.models.detection import RetinaNet_ResNet50_FPN_V2_Weights
from torchvision.transforms import functional as F
import os
from datetime import datetime
from collections import Counter
import numpy as np

# COCO dataset class labels (80 classes + background)
COCO_CLASSES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A', 'N/A',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'N/A', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
    'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
    'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table',
    'N/A', 'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'N/A', 'book',
    'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]


def load_model(device=None):
    """
    Load the RetinaNet model with pretrained weights.
    
    Args:
        device: torch device to load model on. If None, uses CUDA if available.
        
    Returns:
        model: The loaded RetinaNet model in evaluation mode.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Loading model on device: {device}")
    
    # Load pretrained weights
    weights = RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT
    model = torchvision.models.detection.retinanet_resnet50_fpn_v2(weights=weights)
    
    # Move model to device and set to evaluation mode
    model = model.to(device)
    model.eval()
    
    return model


def predict(image, model, threshold=0.40, device=None):
    """
    Perform object detection on an image.
    
    Args:
        image: PIL Image object
        model: Loaded RetinaNet model
        threshold: Confidence threshold for detections (default: 0.40)
        device: torch device for inference
        
    Returns:
        boxes: numpy array of bounding boxes [x1, y1, x2, y2]
        labels: numpy array of class labels
        scores: numpy array of confidence scores
        counts: Counter object with class name counts
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Convert image to tensor and add batch dimension
    img_tensor = F.to_tensor(image).unsqueeze(0).to(device)
    
    # Perform inference
    with torch.no_grad():
        predictions = model(img_tensor)
    
    # Extract predictions
    pred = predictions[0]
    scores = pred['scores'].cpu().numpy()
    boxes = pred['boxes'].cpu().numpy()
    labels = pred['labels'].cpu().numpy()
    
    # Filter by confidence threshold
    mask = scores > threshold
    filtered_scores = scores[mask]
    filtered_boxes = boxes[mask]
    filtered_labels = labels[mask]
    
    # Count occurrences of each class (excluding N/A classes)
    class_names = [COCO_CLASSES[label] for label in filtered_labels]
    valid_class_names = [name for name in class_names if name != 'N/A']
    counts = Counter(valid_class_names)
    
    return filtered_boxes, filtered_labels, filtered_scores, counts


def apply_nms(boxes, scores, labels, iou_threshold=0.5):
    """
    Apply Non-Maximum Suppression to remove overlapping boxes.
    
    Args:
        boxes: numpy array of bounding boxes
        scores: numpy array of confidence scores
        labels: numpy array of class labels
        iou_threshold: IoU threshold for NMS
        
    Returns:
        Filtered boxes, scores, and labels after NMS
    """
    if len(boxes) == 0:
        return boxes, scores, labels
    
    # Convert to torch tensors for NMS
    boxes_tensor = torch.from_numpy(boxes)
    scores_tensor = torch.from_numpy(scores)
    
    # Apply NMS
    keep_indices = torchvision.ops.nms(boxes_tensor, scores_tensor, iou_threshold)
    keep_indices = keep_indices.cpu().numpy()
    
    return boxes[keep_indices], scores[keep_indices], labels[keep_indices]


def save_result(image, output_dir="Output/annotated_images"):
    """
    Save the annotated image with a timestamp.
    
    Args:
        image: PIL Image object to save
        output_dir: Directory to save the image (default: Output/annotated_images)
        
    Returns:
        file_path: Path where the image was saved
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = os.path.join(output_dir, f"detected_{timestamp}.jpg")
    
    # Save image with high quality
    image.save(file_path, quality=95)
    
    print(f"Image saved to: {file_path}")
    return file_path


def get_detection_statistics(boxes, labels, scores):
    """
    Calculate statistics about the detections.
    
    Args:
        boxes: numpy array of bounding boxes
        labels: numpy array of class labels
        scores: numpy array of confidence scores
        
    Returns:
        Dictionary containing detection statistics
    """
    if len(boxes) == 0:
        return {
            'total_detections': 0,
            'unique_classes': 0,
            'avg_confidence': 0.0,
            'max_confidence': 0.0,
            'min_confidence': 0.0
        }
    
    stats = {
        'total_detections': len(boxes),
        'unique_classes': len(np.unique(labels)),
        'avg_confidence': float(np.mean(scores)),
        'max_confidence': float(np.max(scores)),
        'min_confidence': float(np.min(scores)),
        'class_distribution': Counter([COCO_CLASSES[l] for l in labels])
    }
    
    return stats


def format_detection_results(boxes, labels, scores):
    """
    Format detection results into a structured list.
    
    Args:
        boxes: numpy array of bounding boxes
        labels: numpy array of class labels
        scores: numpy array of confidence scores
        
    Returns:
        List of dictionaries containing detection information
    """
    results = []
    
    for idx, (box, label, score) in enumerate(zip(boxes, labels, scores)):
        result = {
            'detection_id': idx + 1,
            'class_name': COCO_CLASSES[label],
            'class_id': int(label),
            'confidence': float(score),
            'bbox': {
                'x1': float(box[0]),
                'y1': float(box[1]),
                'x2': float(box[2]),
                'y2': float(box[3]),
                'width': float(box[2] - box[0]),
                'height': float(box[3] - box[1])
            }
        }
        results.append(result)
    
    return results


def calculate_iou(box1, box2):
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.
    
    Args:
        box1: [x1, y1, x2, y2]
        box2: [x1, y1, x2, y2]
        
    Returns:
        IoU value between 0 and 1
    """
    # Calculate intersection area
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    
    # Calculate union area
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = box1_area + box2_area - intersection
    
    # Calculate IoU
    iou = intersection / union if union > 0 else 0
    
    return iou