import os
import cv2
import time
from ultralytics import YOLO

# ---------- Konfigurasi ----------
MODEL_PATH = os.path.join("model_asv_2024", "bola.pt")
VIDEO_PATH = os.path.join("video", "edit_perjalanan_kapal.mp4")
CONF_THRESH = 0.35

# Warna dalam format BGR (Blue, Green, Red)
COLOR_GREEN = (0, 255, 0)
COLOR_RED   = (0, 0, 255)
COLOR_CYAN  = (255, 255, 0)
COLOR_ORANGE = (0, 165, 255)

def main():
    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(VIDEO_PATH)
    
    if not cap.isOpened():
        print("[ERROR] Tidak dapat membuka video.")
        return
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_center_x = frame_width // 2
    prev_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # FPS
        current_time = time.time()
        fps = 1 / (current_time - prev_time)
        prev_time = current_time
        results = model(frame, conf=CONF_THRESH, stream=True, verbose=False)

        # Variabel untuk menyimpan data deteksi
        red_buoys = []
        green_buoys = []
        obstacle_count = 0
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                if cls_id == 0:
                    green_buoys.append((cx, cy, x1, y1, x2, y2, conf))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_GREEN, 2)
                    cv2.putText(frame, f"green {conf:.0%}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_GREEN, 2)
                elif cls_id == 1:
                    red_buoys.append((cx, cy, x1, y1, x2, y2, conf))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_RED, 2)
                    cv2.putText(frame, f"red {conf:.0%}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_RED, 2)
                elif cls_id == 2:
                    obstacle_count += 1
                    cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_ORANGE, 2)
                    cv2.putText(frame, f"obstacle {conf:.0%}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_ORANGE, 2)

        # LOGIKA MIDPOINT & NAVIGASI 
        arah = "TIDAK TAHU"
        koreksi = 0

        # Cari buoy yang paling dekat dengan kapal (Nilai Y paling besar)
        if red_buoys and green_buoys:
            closest_red = max(red_buoys, key=lambda item: item[1])
            closest_green = max(green_buoys, key=lambda item: item[1])
            cv2.line(frame, (closest_red[0], closest_red[1]), (closest_green[0], closest_green[1]), COLOR_CYAN, 2)
            mid_x = int((closest_red[0] + closest_green[0]) / 2)
            mid_y = int((closest_red[1] + closest_green[1]) / 2)
            cv2.circle(frame, (mid_x, mid_y), 8, (255, 255, 255), -1)
            cv2.circle(frame, (mid_x, mid_y), 10, COLOR_CYAN, 2)
            cv2.putText(frame, "MIDPOINT", (mid_x + 15, mid_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_CYAN, 2)

            # Keputusan Navigasi
            deadzone = 50 
            koreksi = mid_x - frame_center_x
            if mid_x > (frame_center_x + deadzone):
                arah = "RIGHT"
            elif mid_x < (frame_center_x - deadzone):
                arah = "LEFT"
            else:
                arah = "STRAIGHT"

        # MEMBUAT HUD
        cv2.rectangle(frame, (10, 10), (300, 180), (50, 50, 50), -1)
        cv2.putText(frame, f"ARAH : {arah}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(frame, f"Buoy Merah : {len(red_buoys)}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_RED, 2)
        cv2.putText(frame, f"Buoy Hijau : {len(green_buoys)}", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_GREEN, 2)
        cv2.putText(frame, f"Obstacle   : {obstacle_count}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_ORANGE, 2)
        cv2.putText(frame, f"FPS : {fps:.1f}", (20, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        arah_indo = "KANAN" if arah == "RIGHT" else "KIRI" if arah == "LEFT" else "LURUS"
        meter_koreksi = abs(koreksi) * 0.01 
        if arah != "TIDAK TAHU":
            cv2.putText(frame, f"=> Koreksi {arah_indo} {meter_koreksi:.2f}m", (20, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_CYAN, 2)
        cv2.imshow("ASV Navigation System", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Selesai.")

if __name__ == "__main__":
    main()