import cv2

MODELS = {
    "1": ("yolo11n.pt", "Muito rápida — demonstrações"),
    "2": ("yolo11s.pt", "Rápida — melhor precisão"),
    "3": ("yolo11m.pt", "Média — GPU recomendada"),
}


def choose_model():
    print("\nEscolha o modelo YOLO:")
    for key, (filename, desc) in MODELS.items():
        print(f"  [{key}] {filename} — {desc}")

    while True:
        choice = input("\nOpção [1-3]: ").strip()
        if choice in MODELS:
            filename, _ = MODELS[choice]
            print(f"Modelo selecionado: {filename}\n")
            return filename
        print("Opção inválida. Digite 1, 2 ou 3.")


def open_webcam(device=0, width=1280, height=720):
    """Abre webcam no Linux com V4L2 + MJPEG (melhor qualidade em 720p via USB)."""
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(device)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    return cap


def draw_capture_info(frame, width, height, model_name=None):
    cv2.putText(
        frame,
        f"Captura: {width}x{height}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    if model_name:
        cv2.putText(
            frame,
            f"Modelo: {model_name}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    return frame
