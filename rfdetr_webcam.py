import cv2
import time
import supervision as sv
from inference import get_model

# --------------------- Load the model ---------------------------
model = get_model("rfdetr-nano")

# --------------------- Webcam Setup -----------------------------
cap = cv2.VideoCapture(0)
# cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
#
# cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
# cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
# cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
# cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

# --------------------- Annotators -------------------------------
box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

prev_time = 0
print("[INFO] Press 'q' to quit.")

# ------------------- Real-Time Loop -----------------------------
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start_time = time.time()

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ----------- Inference -----------------------------------
        predictions = model.infer(rgb_frame, confidence=0.5)[0]
        detections = sv.Detections.from_inference(predictions)

        labels = [
            f"{p.class_name} {p.confidence:.2f}"
            for p in predictions.predictions
        ]

        # ----------- Annotation ----------------------------------
        annotated_frame = frame.copy()
        annotated_frame = box_annotator.annotate(
            annotated_frame, detections
        )
        annotated_frame = label_annotator.annotate(
            annotated_frame, detections, labels
        )

        # ----------- FPS Calculation ------------------------------
        fps = 1 / (time.time() - start_time)
        cv2.putText(
            annotated_frame,
            f"FPS: {int(fps)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

        cv2.imshow(
            "RF-DETR Real-Time Object Detection",
            annotated_frame
        )

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
