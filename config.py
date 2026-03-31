# config.py

# Ustawienia kamery i modeli
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
YOLO_CONFIDENCE = 0.55
CLIP_INTERVAL = 5 # Co ile klatek odświeżamy CLIP-a

# Zestaw klas YOLO do śledzenia (0: osoba, 41: kubek, 63: laptop, 67: telefon, 73: książka)
TARGET_CLASSES = [0, 41, 63, 67, 73]

# Słownik: [Angielski prompt dla CLIP] -> [Polski tekst na ekran]
# Dodaliśmy polskie znaki!
LABEL_MAP = {
    "a close-up photo of a person's face looking directly at the camera": "Uczestnik stoiska",
    "a photo of a person standing or walking": "Osoba",
    
    "a photo of a student writing in a campus notebook": "Pisze notatki",
    "an open notebook with handwritten notes on a desk": "Notatnik / Dokument",
    "a thick academic textbook about science on a desk": "Podręcznik",
    
    "a photo of a student holding a plastic water bottle": "Pije wodę",
    "a student holding a ceramic mug with coffee next to campus notes": "Kawa na zaliczenie",
    "a close-up of a hand holding a modern smartphone": "Sprawdza telefon",
    
    "a laptop screen displaying lines of computer code or data": "Pracuje nad kodem",
    "a student sitting with an open laptop": "Laptop stacjonarny",

    # Kosz na śmieci
    "a photo of a blank wall or background": "IGNORE",
    "a photo of clothing or fabric": "IGNORE",
    "a blurry photo of nothing in particular": "IGNORE",
    "a photo of an unknown object": "IGNORE"
}