import argparse

from ultralytics import YOLO
import cv2

from webcam_utils import MODELS, choose_model, draw_capture_info, open_webcam

CAP_WIDTH = 1280
CAP_HEIGHT = 720

WINDOW_NAME = "YOLO Webcam"
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720


def main():
    parser = argparse.ArgumentParser(description="Detecção YOLO com webcam")
    parser.add_argument(
        "--model",
        metavar="ARQUIVO",
        help="Pula o menu interativo (ex.: yolo11s.pt)",
        choices=[filename for filename, _ in MODELS.values()],
    )
    args = parser.parse_args()

    model_path = args.model or choose_model()
    model = YOLO(model_path)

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

        results = model(frame)
        annotated_frame = results[0].plot()
        annotated_frame = draw_capture_info(
            annotated_frame, frame.shape[1], frame.shape[0], model_path
        )

        cv2.imshow(WINDOW_NAME, annotated_frame)

        if cv2.waitKey(1) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
