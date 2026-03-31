import cv2
import yaml
import logging
from typing import Optional, Tuple
import numpy as np


class CameraManager:
    """Zarządza kamerą i przechwytywaniem klatek."""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.config = self._load_config(config_path)
        self.cap = None
        self.logger = self._setup_logger()
        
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
            'camera': {
                'width': 1280,
                'height': 720,
                'device_id': 0,
                'fps': 30
            }
        }
    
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
    
    def initialize(self) -> bool:
        """Inicjalizuje kamerę."""
        try:
            device_id = self.config['camera']['device_id']
            self.cap = cv2.VideoCapture(device_id)
            
            if not self.cap.isOpened():
                self.logger.error(f"Nie można otworzyć kamery o ID {device_id}")
                return False
            
            # Ustawienia kamery
            width = self.config['camera']['width']
            height = self.config['camera']['height']
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            
            self.logger.info(f"Kamera zainicjalizowana: {width}x{height}")
            return True
            
        except Exception as e:
            self.logger.error(f"Błąd inicjalizacji kamery: {e}")
            return False
    
    def get_frame(self) -> Optional[np.ndarray]:
        """Pobiera klatkę z kamery."""
        if self.cap is None:
            self.logger.error("Kamera nie zainicjalizowana")
            return None
        
        ret, frame = self.cap.read()
        if not ret:
            self.logger.warning("Nie udało się przechwycić klatki")
            return None
        
        return frame
    
    def get_frame_size(self) -> Tuple[int, int]:
        """Zwraca rozmiar klatki."""
        if self.cap is None:
            return (self.config['camera']['width'], self.config['camera']['height'])
        
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (width, height)
    
    def get_scan_zone_coords(self) -> Tuple[int, int, int, int]:
        """Zwraca współrzędne strefy skanowania."""
        width, height = self.get_frame_size()
        
        x1_percent = self.config['scan_zone']['x1_percent']
        y1_percent = self.config['scan_zone']['y1_percent']
        x2_percent = self.config['scan_zone']['x2_percent']
        y2_percent = self.config['scan_zone']['y2_percent']
        
        x1 = int(width * x1_percent)
        y1 = int(height * y1_percent)
        x2 = int(width * x2_percent)
        y2 = int(height * y2_percent)
        
        return (x1, y1, x2, y2)
    
    def release(self):
        """Zwalnia zasoby kamery."""
        if self.cap is not None:
            self.cap.release()
            self.logger.info("Zasoby kamery zwolnione")
    
    def __enter__(self):
        """Kontekstowy menedżer."""
        self.initialize()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Czyszczenie zasobów."""
        self.release()