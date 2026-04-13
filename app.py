import cv2
import time
from ultralytics import YOLO

def get_video_time(cap):
    msec = cap.get(cv2.CAP_PROP_POS_MSEC)
    total_seconds = int(msec / 1000)
    minutes = total_seconds // 60
    seconds = total_seconds % 60
    return minutes, seconds

model = YOLO("12n.pt")
video_path = "video_test.MP4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Gagal membuka video!")
    exit()

line_y = 400
offset = 10
counter = set()
total = 0

start_time = time.time()
frame_count = 0
paused = False

while True:

    if not paused:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        results = model.track(frame, persist=True, conf=0.8, imgsz=640)
        annotated_frame = results[0].plot()

        minutes, seconds = get_video_time(cap)
        timestamp_text = f"{minutes:02d}:{seconds:02d}"

        cv2.line(
            annotated_frame,
            (0, line_y),
            (frame.shape[1], line_y),
            (0, 255, 255),
            3
        )

        if results[0].boxes.id is not None:
            ids = results[0].boxes.id.cpu().numpy().astype(int)
            boxes = results[0].boxes.xyxy.cpu().numpy()

            for box, track_id in zip(boxes, ids):
                x1, y1, x2, y2 = box
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

                cv2.circle(annotated_frame, (cx, cy), 4, (0, 0, 255), -1)

                if (line_y - offset) < cy < (line_y + offset):
                    if track_id not in counter:
                        counter.add(track_id)
                        total += 1

        cv2.putText(
            annotated_frame,
            f"Jumlah Mobil: {total}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            3
        )

        h, w, _ = annotated_frame.shape

        cv2.putText(
            annotated_frame,
            timestamp_text,
            (w - 100, 40), 
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

    cv2.imshow("VCON : Penghitung Mobil YOLO 12", annotated_frame)

    key = cv2.waitKey(30) & 0xFF

    if key == ord('p'):
        paused = not paused
        print("PAUSE" if paused else "LANJUT")

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

end_time = time.time()
duration = end_time - start_time
fps = frame_count / duration if duration > 0 else 0

print("\n============================================")
print(f"Total frame diproses : {frame_count}")
print(f"Durasi proses        : {duration:.2f} detik")
print(f"FPS rata-rata        : {fps:.2f} FPS")
print(f"Total kendaraan      : {total}")
print("============================================\n")
