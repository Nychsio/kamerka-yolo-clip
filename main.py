import cv2
import torch
from ultralytics import YOLO
import open_clip
from PIL import Image
import time
import threading
import queue

# Nasze moduły
from config import CAMERA_WIDTH, CAMERA_HEIGHT, YOLO_CONFIDENCE, TARGET_CLASSES, LABEL_MAP
from ui import draw_polish_text, draw_fps

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Inicjalizacja systemu. Urządzenie: {device}")

print("Ładowanie modelu YOLOv8s...")
yolo_model = YOLO("yolov8s.pt") 

print("Ładowanie modelu CLIP (ViT-B-16)...")
clip_model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-16', pretrained='openai')
clip_model = clip_model.to(device)
tokenizer = open_clip.get_tokenizer('ViT-B-16')

english_prompts = list(LABEL_MAP.keys())
text_tokens = tokenizer(english_prompts).to(device)
with torch.no_grad():
    text_features = clip_model.encode_text(text_tokens)
    text_features /= text_features.norm(dim=-1, keepdim=True)

# --- WIELOWĄTKOWOŚĆ: Przygotowanie dla CLIP-a ---
description_cache = {}
clip_queue = queue.Queue(maxsize=2) # Bardzo mała kolejka, żeby analizować tylko "świeże" klatki

def clip_worker():
    """Ten kod kręci się w tle i analizuje obrazki niezależnie od kamery."""
    while True:
        try:
            # Czekamy na nowe zadanie do 1 sekundy
            track_id, crop_img = clip_queue.get(timeout=1)
            
            pil_img = Image.fromarray(cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB))
            image_tensor = preprocess(pil_img).unsqueeze(0).to(device)
            
            with torch.no_grad():
                image_features = clip_model.encode_image(image_tensor)
                image_features /= image_features.norm(dim=-1, keepdim=True)
                
                similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
                best_idx = similarity[0].argmax().item()
                
                best_english_prompt = english_prompts[best_idx]
                best_polish_label = LABEL_MAP[best_english_prompt]
                
                # Zapisujemy wynik do pamięci podręcznej głównego wątku
                description_cache[track_id] = best_polish_label
            
            clip_queue.task_done()
        except queue.Empty:
            continue
        except Exception as e:
            pass # Ignorujemy błędy wątku, żeby nie wysypać aplikacji

# Uruchomienie CLIP-a jako pracownika w tle (daemon = zamknie się razem z głównym programem)
worker_thread = threading.Thread(target=clip_worker, daemon=True)
worker_thread.start()

# --- KONFIGURACJA KAMERY ---
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

# Wyliczanie współrzędnych "Strefy Skanowania" na środku ekranu
ZONE_X1 = int(CAMERA_WIDTH * 0.25)
ZONE_Y1 = int(CAMERA_HEIGHT * 0.15)
ZONE_X2 = int(CAMERA_WIDTH * 0.75)
ZONE_Y2 = int(CAMERA_HEIGHT * 0.85)

print("Myśląca Kamera uruchomiona... Wciśnij 'q' aby wyjść.")

while cap.isOpened():
    start_time = time.time()
    ret, frame = cap.read()
    if not ret:
        break

    h_frame, w_frame, _ = frame.shape

    # Rysowanie Strefy Skanowania (półprzezroczysty celownik)
    cv2.rectangle(frame, (ZONE_X1, ZONE_Y1), (ZONE_X2, ZONE_Y2), (255, 255, 255), 2)
    cv2.putText(frame, "STREFA SKANOWANIA", (ZONE_X1, ZONE_Y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    results = yolo_model.track(frame, persist=True, verbose=False, conf=YOLO_CONFIDENCE, classes=TARGET_CLASSES)

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.int().cpu().numpy()

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = map(int, box)
            
            # Obliczanie środka obiektu
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            # SPRAWDZENIE: Czy obiekt jest wewnątrz Strefy Skanowania?
            if ZONE_X1 < center_x < ZONE_X2 and ZONE_Y1 < center_y < ZONE_Y2:

                # Jeśli nie mamy opisu i kolejka CLIP-a ma miejsce, wysyłamy obrazek do analizy w tle
                if track_id not in description_cache:
                    description_cache[track_id] = "Analizuje..." # Tekst tymczasowy
                    
                    pad = 25
                    crop_x1, crop_y1 = max(0, x1 - pad), max(0, y1 - pad)
                    crop_x2, crop_y2 = min(w_frame, x2 + pad), min(h_frame, y2 + pad)
                    crop_img = frame[crop_y1:crop_y2, crop_x1:crop_x2]
                    
                    if crop_img.size > 0 and not clip_queue.full():
                        clip_queue.put((track_id, crop_img.copy()))

                label_text = description_cache.get(track_id, "")
                
                if label_text != "IGNORE" and label_text != "":
                    # Rysujemy obiekt tylko wtedy, gdy jest w strefie i nie został odrzucony
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    frame = draw_polish_text(frame, label_text, (x1, max(0, y1 - 30)))

    # Obliczanie i rysowanie FPS nałożonego na klatkę
    fps = 1.0 / (time.time() - start_time)
    frame = draw_fps(frame, fps)

    cv2.imshow("Myslaca Kamera - AI", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()