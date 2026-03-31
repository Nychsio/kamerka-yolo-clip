import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import logging
import time
from typing import Tuple, Optional, List, Dict, Any
import yaml
from dataclasses import dataclass
import math


@dataclass
class UITheme:
    """Temat interfejsu użytkownika."""
    primary: Tuple[int, int, int]
    secondary: Tuple[int, int, int]
    success: Tuple[int, int, int]
    warning: Tuple[int, int, int]
    danger: Tuple[int, int, int]
    text: Tuple[int, int, int]
    background: Tuple[int, int, int]
    highlight: Tuple[int, int, int]


class UIManager:
    """Zarządza interfejsem użytkownika i wizualizacją."""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.config = self._load_config(config_path)
        self.theme = self._create_theme()
        self.font = self._load_font()
        self.logger = self._setup_logger()
        
        # Stan UI
        self.fps_history = []
        self.object_count_history = []
        self.last_update_time = time.time()
        
    def _load_config(self, config_path: str) -> dict:
        """Ładuje konfigurację z pliku YAML."""
        try:
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            self.logger.warning(f"Plik konfiguracyjny {config_path} nie znaleziony, używam domyślnych wartości")
            return self._get_default_config()
    
    def _get_default_config(self) -> dict:
        """Zwraca domyślną konfigurację."""
        return {
            'ui': {
                'theme': 'dark',
                'font_path': '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
                'font_size': 20,
                'show_fps': True,
                'show_stats': True,
                'show_xai': True,
                'animation_enabled': True
            },
            'colors': {
                'primary': [0, 150, 255],
                'secondary': [255, 100, 0],
                'success': [0, 255, 100],
                'warning': [255, 255, 0],
                'danger': [255, 50, 50],
                'text': [255, 255, 255],
                'background': [20, 20, 40]
            }
        }
    
    def _create_theme(self) -> UITheme:
        """Tworzy temat na podstawie konfiguracji."""
        colors = self.config['colors']
        return UITheme(
            primary=tuple(colors['primary']),
            secondary=tuple(colors['secondary']),
            success=tuple(colors['success']),
            warning=tuple(colors['warning']),
            danger=tuple(colors['danger']),
            text=tuple(colors['text']),
            background=tuple(colors['background']),
            highlight=(255, 255, 255, 180)  # Półprzezroczysty biały
        )
    
    def _load_font(self) -> Optional[ImageFont.FreeTypeFont]:
        """Ładuje czcionkę."""
        try:
            font_path = self.config['ui']['font_path']
            font_size = self.config['ui']['font_size']
            return ImageFont.truetype(font_path, font_size)
        except (IOError, OSError):
            self.logger.warning("Nie można załadować czcionki, używam domyślnej")
            return ImageFont.load_default()
    
    def _setup_logger(self) -> logging.Logger:
        """Konfiguruje logger."""
        logger = logging.getLogger(__name__)
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger
    
    def draw_scan_zone(self, frame: np.ndarray, scan_zone: Tuple[int, int, int, int]) -> np.ndarray:
        """Rysuje strefę skanowania."""
        x1, y1, x2, y2 = scan_zone
        
        # Półprzezroczyste tło strefy
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), self.theme.background, -1)
        frame = cv2.addWeighted(overlay, 0.2, frame, 0.8, 0)
        
        # Obramowanie strefy
        color = tuple(self.config['scan_zone']['color'])
        thickness = self.config['scan_zone']['thickness']
        
        # Główne obramowanie
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        
        # Narożniki (HUD style)
        corner_length = 20
        # Lewy górny
        cv2.line(frame, (x1, y1), (x1 + corner_length, y1), color, thickness)
        cv2.line(frame, (x1, y1), (x1, y1 + corner_length), color, thickness)
        # Prawy górny
        cv2.line(frame, (x2, y1), (x2 - corner_length, y1), color, thickness)
        cv2.line(frame, (x2, y1), (x2, y1 + corner_length), color, thickness)
        # Lewy dolny
        cv2.line(frame, (x1, y2), (x1 + corner_length, y2), color, thickness)
        cv2.line(frame, (x1, y2), (x1, y2 - corner_length), color, thickness)
        # Prawy dolny
        cv2.line(frame, (x2, y2), (x2 - corner_length, y2), color, thickness)
        cv2.line(frame, (x2, y2), (x2, y2 - corner_length), color, thickness)
        
        # Etykieta strefy
        label = "STREFA SKANOWANIA"
        font_scale = 0.6
        font_thickness = 2
        (label_width, label_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )
        
        label_x = x1 + (x2 - x1 - label_width) // 2
        label_y = y1 - 10
        
        # Tło etykiety
        cv2.rectangle(
            frame,
            (label_x - 5, label_y - label_height - 5),
            (label_x + label_width + 5, label_y + 5),
            self.theme.background,
            -1
        )
        
        # Tekst etykiety
        cv2.putText(
            frame, label, (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, color,
            font_thickness, cv2.LINE_AA
        )
        
        return frame
    
    def draw_object(self, frame: np.ndarray, detection: Dict[str, Any], 
                   classification: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """Rysuje obiekt z etykietą."""
        x1, y1, x2, y2 = detection['bbox']
        track_id = detection['track_id']
        confidence = detection['confidence']
        
        # Kolor obiektu na podstawie pewności
        if confidence > 0.8:
            color = self.theme.success
        elif confidence > 0.6:
            color = self.theme.warning
        else:
            color = self.theme.danger
        
        # Obramowanie obiektu
        thickness = 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        
        # ID śledzenia w lewym górnym rogu
        id_text = f"ID: {track_id}"
        cv2.putText(
            frame, id_text, (x1, max(0, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color,
            1, cv2.LINE_AA
        )
        
        # Etykieta klasyfikacji
        if classification and classification.get('label'):
            label = classification['label']
            
            # Pomijanie obiektów oznaczonych jako IGNORE
            if label == "IGNORE":
                return frame
            
            # Rysowanie etykiety z tłem
            frame = self._draw_label_with_background(frame, label, (x1, max(0, y1 - 30)))
            
            # Dodanie informacji o pewności jeśli XAI włączone
            if self.config['ui']['show_xai'] and classification.get('confidence'):
                conf = classification['confidence']
                conf_text = f"{conf:.1%}"
                conf_color = self._get_confidence_color(conf)
                
                # Mały pasek pewności pod etykietą
                bar_width = 100
                bar_height = 4
                bar_x = x1
                bar_y = max(0, y1 - 25)
                
                # Tło paska
                cv2.rectangle(
                    frame,
                    (bar_x, bar_y),
                    (bar_x + bar_width, bar_y + bar_height),
                    (50, 50, 50),
                    -1
                )
                
                # Wypełniony pasek
                fill_width = int(bar_width * conf)
                cv2.rectangle(
                    frame,
                    (bar_x, bar_y),
                    (bar_x + fill_width, bar_y + bar_height),
                    conf_color,
                    -1
                )
        
        return frame
    
    def _draw_label_with_background(self, frame: np.ndarray, text: str, 
                                   position: Tuple[int, int]) -> np.ndarray:
        """Rysuje tekst z półprzezroczystym tłem."""
        # Konwersja do PIL dla lepszego renderowania tekstu
        img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil, "RGBA")
        
        # Obliczanie rozmiaru tekstu
        text_bbox = draw.textbbox(position, text, font=self.font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
        
        # Półprzezroczyste tło
        padding = 8
        bg_rect = [
            position[0] - padding,
            position[1] - padding,
            position[0] + text_width + padding,
            position[1] + text_height + padding
        ]
        
        # Zaokrąglone rogi
        draw.rounded_rectangle(
            bg_rect,
            radius=5,
            fill=self.theme.background + (200,)  # Z przezroczystością
        )
        
        # Tekst
        draw.text(
            position,
            text,
            font=self.font,
            fill=self.theme.text + (255,)
        )
        
        # Konwersja z powrotem do OpenCV
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    
    def _get_confidence_color(self, confidence: float) -> Tuple[int, int, int]:
        """Zwraca kolor na podstawie poziomu pewności."""
        if confidence > 0.8:
            return self.theme.success
        elif confidence > 0.6:
            return self.theme.warning
        else:
            return self.theme.danger
    
    def draw_fps(self, frame: np.ndarray, fps: float) -> np.ndarray:
        """Rysuje licznik FPS."""
        if not self.config['ui']['show_fps']:
            return frame
        
        # Aktualizacja historii
        self.fps_history.append(fps)
        if len(self.fps_history) > 60:  # Ostatnie 60 klatek
            self.fps_history.pop(0)
        
        # Średni FPS
        avg_fps = sum(self.fps_history) / len(self.fps_history) if self.fps_history else fps
        
        # Tworzenie tekstu
        text = f"FPS: {int(fps)} ({int(avg_fps)} avg)"
        h, w = frame.shape[:2]
        
        # Nowoczesny panel FPS
        panel_width = 180
        panel_height = 50
        panel_x = w - panel_width - 10
        panel_y = 10
        
        # Półprzezroczyste tło panelu
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (panel_x, panel_y),
            (panel_x + panel_width, panel_y + panel_height),
            self.theme.background,
            -1
        )
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        # Obramowanie panelu
        cv2.rectangle(
            frame,
            (panel_x, panel_y),
            (panel_x + panel_width, panel_y + panel_height),
            self.theme.primary,
            1
        )
        
        # Tekst FPS
        cv2.putText(
            frame, text, (panel_x + 10, panel_y + 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.theme.text,
            2, cv2.LINE_AA
        )
        
        # Mały wykres FPS
        if len(self.fps_history) > 1:
            graph_width = 60
            graph_height = 20
            graph_x = panel_x + panel_width - graph_width - 10
            graph_y = panel_y + 15
            
            # Tło wykresu
            cv2.rectangle(
                frame,
                (graph_x, graph_y),
                (graph_x + graph_width, graph_y + graph_height),
                (30, 30, 30),
                -1
            )
            
            # Rysowanie linii FPS
            max_fps = max(self.fps_history[-graph_width:] + [1])
            points = []
            
            for i, fps_val in enumerate(self.fps_history[-graph_width:]):
                x = graph_x + i
                y = graph_y + graph_height - int((fps_val / max_fps) * graph_height)
                points.append((x, y))
            
            if len(points) > 1:
                for i in range(1, len(points)):
                    cv2.line(frame, points[i-1], points[i], self.theme.primary, 1)
        
        return frame
    
    def draw_stats_panel(self, frame: np.ndarray, stats: Dict[str, Any]) -> np.ndarray:
        """Rysuje panel statystyk."""
        if not self.config['ui']['show_stats']:
            return frame
        
        h, w = frame.shape[:2]
        
        # Panel statystyk
        panel_width = 250
        panel_height = 150
        panel_x = 10
        panel_y = 10
        
        # Półprzezroczyste tło
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (panel_x, panel_y),
            (panel_x + panel_width, panel_y + panel_height),
            self.theme.background,
            -1
        )
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        # Obramowanie panelu
        cv2.rectangle(
            frame,
            (panel_x, panel_y),
            (panel_x + panel_width, panel_y + panel_height),
            self.theme.primary,
            2
        )
        
        # Tytuł panelu
        title = "STATYSTYKI SYSTEMU"
        cv2.putText(
            frame, title, (panel_x + 10, panel_y + 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.theme.text,
            1, cv2.LINE_AA
        )
        
        # Separator
        cv2.line(
            frame,
            (panel_x + 10, panel_y + 35),
            (panel_x + panel_width - 10, panel_y + 35),
            self.theme.primary,
            1
        )
        
        # Statystyki
        y_offset = 55
        line_height = 25
        
        stats_items = [
            (f"Obiekty: {stats.get('object_count', 0)}", self.theme.text),
            (f"W strefie: {stats.get('objects_in_zone', 0)}", self.theme.success),
            (f"Kolejka CLIP: {stats.get('clip_queue', 0)}", self.theme.warning),
            (f"Cache CLIP: {stats.get('clip_cache', 0)}", self.theme.secondary),
        ]
        
        for text, color in stats_items:
            cv2.putText(
                frame, text, (panel_x + 15, panel_y + y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color,
                1, cv2.LINE_AA
            )
            y_offset += line_height
        
        return frame
    
    def draw_xai_info(self, frame: np.ndarray, classification: Dict[str, Any],
                     position: Tuple[int, int]) -> np.ndarray:
        """Rysuje informacje XAI (Explainable AI)."""
