import cv2
from ultralytics import YOLO

def detect_objects_in_video():
    yolo_model = YOLO('./runs/detect/Normal_Compressed/weights/best.pt')

    video_capture = cv2.VideoCapture(0)

    width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    result_video_path = "detected_objects_video2.mp"
    out = cv2.VideoWriter(result_video_path, fourcc, 20.0, (width, height))

    while True:
        ret, frame = video_capture.read()
        if not ret:
            break

        results = yolo_model(frame)

        for result in results:
            classes = result.names
            cls = result.boxes.cls
            conf = result.boxes.conf
            detections = result.boxes.xyxy

            for pos, detection in enumerate(detections):
                if conf[pos] >= 0.5:
                    xmin, ymin, xmax, ymax = detection
                    label = f"{classes[int(cls[pos])]} {conf[pos]:.2f}"

                    color = (0, 0, 255)
                    cv2.rectangle(
                        frame,
                        (int(xmin), int(ymin)),
                        (int(xmax), int(ymax)),
                        color,
                        2
                    )
                    cv2.putText(
                        frame,
                        label,
                        (int(xmin), int(ymin) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2,
                        cv2.LINE_AA
                    )

        cv2.imshow("YOLOv8 - Deteccao", frame)

        out.write(frame)

        # ✅ Pressione ESC para sair
        if cv2.waitKey(1) & 0xFF == 27:
            break

    video_capture.release()
    out.release()
    cv2.destroyAllWindows()

    return result_video_path


if __name__ == "__main__":
    detect_objects_in_video()
