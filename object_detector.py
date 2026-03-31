import torch
from ultralytics import YOLO
import numpy as np
import logging
from typing import List, Dict, Any, Optional, Tuple
import yaml


class ObjectDetector:
    """Wykrywa i śledzi obiekty za pomocą YOLOv8."""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.config = self._load_config(config_path)
        self.model = None
        self.device = self._get_device()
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
            'yolo': {
                'model_path': 'yolov8s.pt',
                'confidence_threshold': 0.55,
                'target_classes': [0, 41, 63, 67, 73],
                'persist': True
            }
        }
    
    def _get_device(self) -> str:
        """Określa urządzenie (CPU/GPU)."""
        return "cuda" if torch.cuda.is_available() else "cpu"
    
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
        """Inicjalizuje model YOLO."""
        try:
            model_path = self.config['yolo']['model_path']
            self.logger.info(f"Ładowanie modelu YOLO z {model_path} na {self.device}...")
            
            self.model = YOLO(model_path)
            self.logger.info("Model YOLO zainicjalizowany pomyślnie")
            return True
            
        except Exception as e:
            self.logger.error(f"Błąd inicjalizacji modelu YOLO: {e}")
            return False
    
    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Wykrywa obiekty na klatce.
        
        Returns:
            Lista słowników z informacjami o wykrytych obiektach
        """
        if self.model is None:
            self.logger.error("Model YOLO nie zainicjalizowany")
            return []
        
        try:
            # Parametry detekcji
            conf = self.config['yolo']['confidence_threshold']
            classes = self.config['yolo']['target_classes']
            persist = self.config['yolo']['persist']
            
            # Wykonanie detekcji
            results = self.model.track(
                frame, 
                persist=persist, 
                verbose=False, 
                conf=conf, 
                classes=classes
            )
            
            detections = []
            
            if results and len(results) > 0:
                result = results[0]
                
                if result.boxes is not None and result.boxes.id is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    track_ids = result.boxes.id.int().cpu().numpy()
                    confidences = result.boxes.conf.cpu().numpy()
                    class_ids = result.boxes.cls.int().cpu().numpy()
                    
                    for i, (box, track_id, confidence, class_id) in enumerate(
                        zip(boxes, track_ids, confidences, class_ids)
                    ):
                        x1, y1, x2, y2 = map(int, box)
                        
                        detection = {
                            'track_id': int(track_id),
                            'bbox': (x1, y1, x2, y2),
                            'center': ((x1 + x2) // 2, (y1 + y2) // 2),
                            'confidence': float(confidence),
                            'class_id': int(class_id),
                            'width': x2 - x1,
                            'height': y2 - y1,
                            'area': (x2 - x1) * (y2 - y1)
                        }
                        
                        detections.append(detection)
            
            return detections
            
        except Exception as e:
            self.logger.error(f"Błąd podczas detekcji obiektów: {e}")
            return []
    
    def filter_by_scan_zone(self, detections: List[Dict[str, Any]], 
                           scan_zone: Tuple[int, int, int, int]) -> List[Dict[str, Any]]:
        """
        Filtruje detekcje, pozostawiając tylko obiekty w strefie skanowania.
        
        Args:
            detections: Lista wykrytych obiektów
            scan_zone: Krotka (x1, y1, x2, y2) definiująca strefę skanowania
            
        Returns:
            Przefiltrowana lista detekcji
        """
        x1, y1, x2, y2 = scan_zone
        filtered = []
        
        for detection in detections:
            center_x, center_y = detection['center']
            
            if x1 < center_x < x2 and y1 < center_y < y2:
                filtered.append(detection)
        
        return filtered
    
    def get_crop_from_detection(self, frame: np.ndarray, 
                               detection: Dict[str, Any], 
                               padding: int = 25) -> Optional[np.ndarray]:
        """
        Wycina obszar obiektu z klatki z dodatkowym paddingiem.
        
        Args:
            frame: Oryginalna klatka
            detection: Informacje o detekcji
            padding: Dodatkowy margines wokół obiektu
            
        Returns:
            Wycięty obraz lub None jeśli wycięcie nie jest możliwe
        """
        x1, y1, x2, y2 = detection['bbox']
        h, w = frame.shape[:2]
        
        # Zastosowanie paddingu
        crop_x1 = max(0, x1 - padding)
        crop_y1 = max(0, y1 - padding)
        crop_x2 = min(w, x2 + padding)
        crop_y2 = min(h, y2 + padding)
        
        # Sprawdzenie czy wycięcie ma sensowne rozmiary
        if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
            return None
        
        crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
        
        if crop.size == 0:
            return None
        
        return crop
    
    def get_config(self) -> dict:
        """Zwraca konfigurację detektora."""
        return self.config['yolo']