from ultralytics import YOLO
import cv2

from webcam_utils import draw_capture_info, open_webcam

CAP_WIDTH = 1280
CAP_HEIGHT = 720

WINDOW_NAME = "YOLO Webcam — Pessoas"
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720

# Modelo pré-treinado
model = YOLO("yolo11m.pt")

cap = open_webcam(0, CAP_WIDTH, CAP_HEIGHT)

if not cap.isOpened():
    raise RuntimeError("Não foi possível abrir a webcam")

actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Captura: {actual_w}x{actual_h} (pedido: {CAP_WIDTH}x{CAP_HEIGHT})")

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, WINDOW_WIDTH, WINDOW_HEIGHT)

while True:
    success, frame = cap.read()

    if not success:
        break

    # Inferência — apenas pessoas (classe 0)
    results = model(frame, classes=[0])

    # Renderiza bounding boxes
    annotated_frame = results[0].plot()
    annotated_frame = draw_capture_info(annotated_frame, frame.shape[1], frame.shape[0])

    cv2.imshow(WINDOW_NAME, annotated_frame)

    # Pressione Q para sair
    if cv2.waitKey(1) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
