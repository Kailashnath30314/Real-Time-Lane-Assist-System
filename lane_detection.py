import cv2
import numpy as np

class PIDController:
    def __init__(self, kp=0.4, ki=0.01, kd=0.1):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.prev_error = 0
        self.integral = 0

    def compute(self, error):
        self.integral += error
        derivative = error - self.prev_error
        self.prev_error = error
        return (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)

def region_of_interest(img, vertices):
    mask = np.zeros_like(img)
    cv2.fillPoly(mask, vertices, 255)
    return cv2.bitwise_and(img, mask)

def average_slope_intercept(frame, lines):
    left_fit, right_fit = [], []
    if lines is None:
        return None
    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        if x1 == x2:
            continue
        slope, intercept = np.polyfit((x1, x2), (y1, y2), 1)
        if slope < -0.5:
            left_fit.append((slope, intercept))
        elif slope > 0.5:
            right_fit.append((slope, intercept))
    lane_lines = []
    for fit in (left_fit, right_fit):
        if fit:
            slope, intercept = np.mean(fit, axis=0)
            y1 = frame.shape[0]
            y2 = int(y1 * 0.6)
            x1 = int((y1 - intercept) / slope)
            x2 = int((y2 - intercept) / slope)
            lane_lines.append([x1, y1, x2, y2])
    return lane_lines

def process_frame(frame, pid):
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    roi_vertices = np.array([[(100, height), (width // 2 - 50, int(height * 0.6)),
                              (width // 2 + 50, int(height * 0.6)), (width - 100, height)]], dtype=np.int32)
    cropped_edges = region_of_interest(edges, roi_vertices)

    lines = cv2.HoughLinesP(cropped_edges, 2, np.pi / 180, 50, minLineLength=40, maxLineGap=100)
    averaged_lines = average_slope_intercept(frame, lines)

    line_image = np.zeros_like(frame)
    if averaged_lines and len(averaged_lines) == 2:
        for x1, y1, x2, y2 in averaged_lines:
            cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 8)
        lane_center = (averaged_lines[0][0] + averaged_lines[1][0]) // 2
        offset = lane_center - (width // 2)
        steering_correction = pid.compute(offset)

        status = "LANE CENTERED" if abs(offset) < 50 else "WARNING: LANE DRIFT!"
        color = (0, 255, 0) if abs(offset) < 50 else (0, 0, 255)
        cv2.putText(frame, f"{status} | Offset: {offset}px | Steer: {steering_correction:.2f}",
                    (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

    return cv2.addWeighted(frame, 0.8, line_image, 1, 1)

if __name__ == "__main__":
    pid = PIDController()
    cap = cv2.VideoCapture("road_video.mp4")  # Change to 0 for live webcam
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        output = process_frame(frame, pid)
        cv2.imshow("Real-Time Lane Assist System", output)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
