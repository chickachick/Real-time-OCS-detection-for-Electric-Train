from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
import numpy as np


# Load your trained model
#model = YOLO("runs\detect/train5PantographOnly\weights/best.pt")  # update this path if needed


# ========== Helper Functions ==========

def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = box1_area + box2_area - intersection

    return intersection / union if union > 0 else 0.0

def calculate_accuracy(predictions, ground_truth_boxes):
    iou_scores = []

    for gt in ground_truth_boxes:
        gt_bbox = gt["bbox"]
        gt_class = gt["class"]

        for pred in predictions:
            pred_bbox = pred[:4]
            pred_class = int(pred[5])

            if pred_class == gt_class:
                iou = calculate_iou(gt_bbox, pred_bbox)
                iou_scores.append(iou)
                # Optional: comment out to reduce print clutter
                # print(f"IoU between GT {gt_bbox} and Pred {pred_bbox} = {iou:.4f}")

    return np.mean(iou_scores) if iou_scores else 0.0


#Load Model
model = YOLO("runs/detect/train5PantographOnly/weights/best.pt")
print("Model class names:", model.names)

pantograph_class_id = 0  # Confirm this matches your model's class id

#Ground Truth

#GT Box dimensions are [x1, y1, x2, y2]
ground_truth_box = [{"bbox": [285, 285, 690, 430], "class": pantograph_class_id}]

#Video Opening

video_path = "pantographtestvid.mp4"
cap = cv2.VideoCapture(video_path)

frame_index = 0
accuracies = []

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Predict with confidence threshold 0.2 to reduce false positives
    results = model(frame, conf=0.3)
    predictions = results[0].boxes.data.cpu().numpy()

    # Use same GT box for all frames
    gt_boxes = ground_truth_box

    # Draw GT
    for gt in gt_boxes:
        x1, y1, x2, y2 = map(int, gt["bbox"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, "GT", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Draw predictions (red)
    for pred in predictions:
        x1, y1, x2, y2 = map(int, pred[:4])
        pred_class = int(pred[5])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (250, 206, 135), 2)
        cv2.putText(frame, f"Pantograph {pred_class}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (250, 206, 135), 2)

    # Calculate and record accuracy
    accuracy = calculate_accuracy(predictions, gt_boxes)
    print(f"Frame {frame_index} accuracy (mean IoU): {accuracy:.4f}")
    accuracies.append(accuracy)

    # Show frame
    cv2.imshow("Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    frame_index += 1

# Cleanup
cap.release()
cv2.destroyAllWindows()

# Plot accuracy over frames
plt.plot(range(len(accuracies)), accuracies)
plt.xlabel("Frame Index")
plt.ylabel("Mean IoU Accuracy")
plt.title("Pantograph Detection Accuracy Over Frames")
plt.show()
