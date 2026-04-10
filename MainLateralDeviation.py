import cv2
import numpy as np

# Load video
video_path = 'test vid2.mp4'
cap = cv2.VideoCapture(video_path)


# Load YOLO model for pantograph detection
from ultralytics import YOLO
pantograph_model = YOLO("runs/detect/train5PantographOnly/weights/best.pt")  # Update with your trained model path


def estimate_line_thickness(gray_img, x_center, y1, y2):
    y1, y2 = sorted([y1, y2])
    thicknesses = []
    for y in range(y1, y2, 5):
        profile = gray_img[y, x_center-40:x_center+40]
        count = cv2.countNonZero(profile)
        thicknesses.append(count)
    return np.mean(thicknesses)


def get_line_x_at_y(x1, y1, x2, y2, target_y):
    """
    Returns the x-coordinate of the line at a given y-coordinate
    using linear interpolation.
    """
    if y2 == y1:
        return None
    x = x1 + (target_y - y1) * (x2 - x1) / (y2 - y1)
    return int(x)


def calculate_lateral_deviation(line_coords, pantograph_box):
    """
    Calculates lateral deviation between pantograph center
    and overhead line at pantograph top edge.

    Returns:
        deviation_pixels, wire_x, pantograph_center_x
    """
    x1, y1, x2, y2 = line_coords
    x_min, y_min, x_max, y_max = pantograph_box

    pantograph_center_x = (x_min + x_max) // 2
    wire_x = get_line_x_at_y(x1, y1, x2, y2, y_min)

    if wire_x is None:
        return None, None, pantograph_center_x

    deviation = abs(wire_x - pantograph_center_x)
    return deviation, wire_x, pantograph_center_x


prev_line = None
alpha = 0.85  # Smoothing factor (higher = smoother)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Preprocessing for OHL detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)  # Enhance contrast
    blurred = cv2.GaussianBlur(gray, (3,3), 0)
    edges = cv2.Canny(blurred, 100, 150)

    # Detect lines using Hough Line Transform
    lines = cv2.HoughLinesP(edges, 3, np.pi / 180, threshold=150, minLineLength=100, maxLineGap=20)

    best_line = None
    max_thickness = 0

    if lines is not None:
        frame_center_x = frame.shape[1] // 2
        center_margin = frame.shape[1] // 4

        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
            x_avg = (x1 + x2) // 2

            # Filter near-vertical lines within central region
            if angle > 80 and (frame_center_x - center_margin <= x_avg <= frame_center_x + center_margin):
                thickness = estimate_line_thickness(edges, x_avg, y1, y2)
                if thickness > max_thickness:
                    max_thickness = thickness
                    best_line = (x1, y1, x2, y2)

    # Apply smoothing to the detected line
    if best_line is not None:
        if prev_line is not None:
            x1 = int(alpha * prev_line[0] + (1 - alpha) * best_line[0])
            y1 = int(alpha * prev_line[1] + (1 - alpha) * best_line[1])
            x2 = int(alpha * prev_line[2] + (1 - alpha) * best_line[2])
            y2 = int(alpha * prev_line[3] + (1 - alpha) * best_line[3])
            best_line = (x1, y1, x2, y2)
        prev_line = best_line

        # Draw the smoothed line
        #x1, y1, x2, y2 = best_line
       # cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Detect pantograph using YOLO
    results = pantograph_model(frame)

    for box in results[0].boxes.xyxy:
        x_min, y_min, x_max, y_max = map(int, box)

        # Draw pantograph top edge
        cv2.line(frame, (x_min, y_min), (x_max, y_min), (255, 0, 0), 2)

        # Draw pantograph center
        pantograph_center_x = (x_min + x_max) // 2
        cv2.circle(frame, (pantograph_center_x, y_min), 4, (255, 255, 0), -1)
        cv2.putText(frame, "Pantograph Center", (pantograph_center_x + 10, y_min - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

        if best_line is not None:
            deviation, wire_x, pantograph_center_x = calculate_lateral_deviation(
                best_line, (x_min, y_min, x_max, y_max)
            )

            if deviation is not None:
                # Draw wire point at pantograph top y-level
                cv2.circle(frame, (wire_x, y_min), 4, (0, 0, 255), -1)
                #cv2.putText(frame, "Wire Point", (wire_x + 10, y_min + 20),
                 #           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

                # Draw lateral deviation line
                cv2.line(frame, (pantograph_center_x, y_min), (wire_x, y_min), (0, 255, 255), 2)

                # Display deviation value
                cv2.putText(frame, f"Lateral Deviation: {deviation}px",
                            (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    # Display the frame
    cv2.imshow("OHL Contact Point Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
