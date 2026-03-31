# ui.py
from PIL import Image, ImageDraw, ImageFont
import cv2
import numpy as np
import time

def draw_polish_text(img_cv, text, position):
    img_pil = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil, "RGBA") # Dodano wsparcie dla przezroczystości (Alpha)
    
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    except IOError:
        font = ImageFont.load_default()

    x, y = position
    
    # Obliczanie wielkości tekstu, aby narysować pod nim idealnie dopasowane tło
    text_bbox = draw.textbbox((x, y), text, font=font)
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]
    
    # Półprzezroczyste, czarne tło pod tekstem (wygładza wygląd)
    padding = 6
    bg_rect = [x - padding, y - padding, x + text_width + padding, y + text_height + padding]
    draw.rectangle(bg_rect, fill=(0, 0, 0, 160)) # 160 to poziom przezroczystości
    
    # Żółty tekst
    draw.text((x, y), text, font=font, fill=(255, 255, 0, 255))
    
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def draw_fps(frame, fps):
    """Rysuje nowoczesny licznik FPS w prawym górnym rogu."""
    text = f"FPS: {int(fps)}"
    h, w, _ = frame.shape
    
    # Prosty prostokąt w OpenCV dla licznika
    cv2.rectangle(frame, (w - 120, 10), (w - 10, 50), (0, 0, 0), -1)
    cv2.putText(frame, text, (w - 110, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return frame