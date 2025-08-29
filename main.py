import torch
import cv2

# Завантаження попередньо натренованої моделі YOLOv5 (наприклад, yolov5s)
model = torch.hub.load('ultralytics/yolov5', 'yolov5s')  # Використовуємо 'yolov5s' для швидкої детекції

# Відкриття відеофайлу або камери (0 — це камера за замовчуванням)
cap = cv2.VideoCapture('D:/softai/video.mp4')

if not cap.isOpened():  # Перевірка, чи вдалося відкрити відео
    print("Не вдалося відкрити відеофайл або камеру.")
    exit()

while True:
    # Захоплення кадру
    ret, frame = cap.read()
    if not ret:
        print("Не вдалося зчитати кадр.")
        break

    # Виконання детекції об'єктів за допомогою YOLOv5
    results = model(frame)

    # Перевірка, чи є результати
    print(f"Кількість об'єктів на кадрі: {len(results.xywh[0])}")

    # Рендеринг результатів на кадрі
    results.render()  # Наносить розпізнані об'єкти на кадр
    output_frame = results.ims[0].copy()  # Отримуємо оброблений кадр

    # Виведення результатів на екран
    cv2.imshow('YOLOv5 Object Detection', output_frame)

    # Вихід з програми при натисканні 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):  # Вихід при натисканні 'q'
        break

cap.release()
cv2.destroyAllWindows()
