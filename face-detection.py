import cv2
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceDetectorOptions(
    base_options=BaseOptions(
        model_asset_path='blaze_face_short_range.tflite'
    ),
    running_mode=VisionRunningMode.VIDEO
)

detector = FaceDetector.create_from_options(options)

cam = cv2.VideoCapture(0)

frame_count = 0

while True:

    ret, frame = cam.read()

    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    detection_result = detector.detect_for_video(
        mp_image,
        frame_count
    )

    frame_count += 1

    for detection in detection_result.detections:

        bbox = detection.bounding_box

        x = bbox.origin_x
        y = bbox.origin_y
        w = bbox.width
        h = bbox.height

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0,255,0),
            2
        )

        cv2.putText(
            frame,
            "Object Terdeteksi",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0,255,0),
            2
        )

    cv2.imshow("Face Detection", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()