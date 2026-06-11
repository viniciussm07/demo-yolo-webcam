"""Lista resoluções que a webcam consegue capturar de fato."""

import cv2

DEVICE = 0
CANDIDATES = [
    (640, 480),
    (800, 600),
    (1280, 720),
    (1280, 800),
    (1920, 1080),
    (2560, 1440),
    (3840, 2160),
]

cap = cv2.VideoCapture(DEVICE)
if not cap.isOpened():
    raise RuntimeError("Não foi possível abrir a webcam")

default_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
default_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
default_fps = cap.get(cv2.CAP_PROP_FPS)

print(f"Padrão ao abrir: {default_w}x{default_h} @ {default_fps:.0f} fps\n")
print("Resoluções testadas:")

supported = []
for w, h in CANDIDATES:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    ok, frame = cap.read()
    if not ok:
        print(f"  {w}x{h} — falhou ao capturar")
        continue

    actual_w = frame.shape[1]
    actual_h = frame.shape[0]
    mark = "ok" if (actual_w, actual_h) not in [(s[0], s[1]) for s in supported] else "ok (igual anterior)"
    if (actual_w, actual_h) not in [(s[0], s[1]) for s in supported]:
        supported.append((actual_w, actual_h))
    print(f"  pedido {w}x{h} → capturado {actual_w}x{actual_h} [{mark}]")

cap.release()

if supported:
    best = max(supported, key=lambda r: r[0] * r[1])
    print(f"\nMáxima detectada: {best[0]}x{best[1]}")
else:
    print("\nNenhuma resolução capturada com sucesso.")
