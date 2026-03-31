import torch
import open_clip
from PIL import Image
import numpy as np
import logging
import threading
import queue
import time
from typing import Dict, List, Tuple, Optional, Any
import yaml
from dataclasses import dataclass
from collections import deque


@dataclass
class ClassificationResult:
    """Wynik klasyfikacji CLIP."""
    track_id: int
    label: str
    confidence: float
    top_labels: List[Tuple[str, float]]
    timestamp: float


class ClipClassifier:
    """Klasyfikuje obiekty za pomocą modelu CLIP."""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.config = self._load_config(config_path)
        self.device = self._get_device()
        self.model = None
        self.preprocess = None
        self.tokenizer = None
        self.text_features = None
        self.english_prompts = None
        self.label_map = None
        
        # Kolejka i cache
        self.queue = queue.Queue(maxsize=self.config['clip']['queue_size'])
        self.cache: Dict[int, ClassificationResult] = {}
        self.cache_timestamps: Dict[int, float] = {}
        
        # Wątek roboczy
        self.worker_thread = None
        self.running = False
        
        self.logger = self._setup_logger()
        
    def _load_config(self, config_path: str) -> dict:
        """Ładuje konfigurację z pliku YAML."""
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
                
            # Ładowanie mapy etykiet z config.py
            try:
                import config as old_config
                config['label_map'] = old_config.LABEL_MAP
            except ImportError:
                self.logger.warning("Nie można załadować LABEL_MAP z config.py, używam domyślnej")
                config['label_map'] = self._get_default_label_map()
                
            return config
            
        except FileNotFoundError:
            self.logger.warning(f"Plik konfiguracyjny {config_path} nie znaleziony, używam domyślnych wartości")
            return self._get_default_config()
    
    def _get_default_config(self) -> dict:
        """Zwraca domyślną konfigurację."""
        return {
            'clip': {
                'model_name': 'ViT-B-16',
                'pretrained': 'openai',
                'queue_size': 5,
                'batch_size': 1,
                'cache_ttl': 30
            },
            'label_map': self._get_default_label_map()
        }
    
    def _get_default_label_map(self) -> dict:
        """Zwraca domyślną mapę etykiet."""
        return {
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
            "a photo of a blank wall or background": "IGNORE",
            "a photo of clothing or fabric": "IGNORE",
            "a blurry photo of nothing in particular": "IGNORE",
            "a photo of an unknown object": "IGNORE"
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
        """Inicjalizuje model CLIP."""
        try:
            model_name = self.config['clip']['model_name']
            pretrained = self.config['clip']['pretrained']
            
            self.logger.info(f"Ładowanie modelu CLIP ({model_name}) na {self.device}...")
            
            self.model, self.preprocess, self.tokenizer = open_clip.create_model_and_transforms(
                model_name, 
                pretrained=pretrained
            )
            self.model = self.model.to(self.device)
            
            # Przygotowanie cech tekstowych
            self.label_map = self.config['label_map']
            self.english_prompts = list(self.label_map.keys())
            text_tokens = self.tokenizer(self.english_prompts).to(self.device)
            
            with torch.no_grad():
                self.text_features = self.model.encode_text(text_tokens)
                self.text_features /= self.text_features.norm(dim=-1, keepdim=True)
            
            # Uruchomienie wątku roboczego
            self.running = True
            self.worker_thread = threading.Thread(target=self._worker, daemon=True)
            self.worker_thread.start()
            
            self.logger.info("Model CLIP zainicjalizowany pomyślnie")
            return True
            
        except Exception as e:
            self.logger.error(f"Błąd inicjalizacji modelu CLIP: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            return False
    
    def _worker(self):
        """Wątek roboczy przetwarzający obrazy z kolejki."""
        while self.running:
            try:
                # Czekamy na nowe zadanie
                track_id, crop_img = self.queue.get(timeout=1)
                
                # Klasyfikacja
                result = self._classify_image(track_id, crop_img)
                
                if result:
                    # Aktualizacja cache
                    self.cache[track_id] = result
                    self.cache_timestamps[track_id] = time.time()
                
                self.queue.task_done()
                
            except queue.Empty:
                continue
            except Exception as e:
                self.logger.error(f"Błąd w wątku roboczym CLIP: {e}")
                time.sleep(0.1)
    
    def _classify_image(self, track_id: int, crop_img: np.ndarray) -> Optional[ClassificationResult]:
        """Klasyfikuje pojedynczy obraz."""
        try:
            # Konwersja do PIL
            pil_img = Image.fromarray(cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB))
            
            # Przetwarzanie
            image_tensor = self.preprocess(pil_img).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                # Ekstrakcja cech
                image_features = self.model.encode_image(image_tensor)
                image_features /= image_features.norm(dim=-1, keepdim=True)
                
                # Obliczenie podobieństwa
                similarity = (100.0 * image_features @ self.text_features.T).softmax(dim=-1)
                similarity_scores = similarity[0].cpu().numpy()
                
                # Znalezienie najlepszej etykiety
                best_idx = similarity_scores.argmax()
                best_english_prompt = self.english_prompts[best_idx]
                best_polish_label = self.label_map[best_english_prompt]
                best_confidence = float(similarity_scores[best_idx])
                
                # Top N etykiet
                top_n = self.config.get('xai', {}).get('show_top_n', 3)
                top_indices = similarity_scores.argsort()[-top_n:][::-1]
                top_labels = []
                
                for idx in top_indices:
                    english_prompt = self.english_prompts[idx]
                    polish_label = self.label_map[english_prompt]
                    confidence = float(similarity_scores[idx])
                    top_labels.append((polish_label, confidence))
                
                # Tworzenie wyniku
                result = ClassificationResult(
                    track_id=track_id,
                    label=best_polish_label,
                    confidence=best_confidence,
                    top_labels=top_labels,
                    timestamp=time.time()
                )
                
                return result
                
        except Exception as e:
            self.logger.error(f"Błąd klasyfikacji obrazu dla track_id {track_id}: {e}")
            return None
    
    def submit_for_classification(self, track_id: int, crop_img: np.ndarray) -> bool:
        """
        Dodaje obraz do kolejki klasyfikacji.
        
        Returns:
            True jeśli obraz został dodany do kolejki, False w przeciwnym razie
        """
        # Sprawdzenie czy już mamy wynik w cache
        if track_id in self.cache:
            cache_age = time.time() - self.cache_timestamps.get(track_id, 0)
            if cache_age < self.config['clip']['cache_ttl']:
                return False
        
        # Sprawdzenie czy kolejka jest pełna
        if self.queue.full():
            self.logger.warning(f"Kolejka CLIP pełna, pomijanie track_id {track_id}")
            return False
        
        # Dodanie do kolejki
        try:
            self.queue.put((track_id, crop_img.copy()))
            return True
        except Exception as e:
            self.logger.error(f"Błąd dodawania do kolejki CLIP: {e}")
            return False
    
    def get_classification(self, track_id: int) -> Optional[ClassificationResult]:
        """Pobiera wynik klasyfikacji z cache."""
        # Czyszczenie starego cache
        self._clean_cache()
        
        return self.cache.get(track_id)
    
    def _clean_cache(self):
        """Czyści stare wpisy z cache."""
        current_time = time.time()
        ttl = self.config['clip']['cache_ttl']
        
        to_remove = []
        for track_id, timestamp in self.cache_timestamps.items():
            if current_time - timestamp > ttl:
                to_remove.append(track_id)
        
        for track_id in to_remove:
            self.cache.pop(track_id, None)
            self.cache_timestamps.pop(track_id, None)
    
    def get_queue_size(self) -> int:
        """Zwraca rozmiar kolejki."""
        return self.queue.qsize()
    
    def get_cache_size(self) -> int:
        """Zwraca rozmiar cache."""
        return len(self.cache)
    
    def shutdown(self):
        """Zatrzymuje klasyfikator."""
        self.running = False
        if self.worker_thread:
            self.worker_thread.join(timeout=2)
        self.logger.info("Klasyfikator CLIP zatrzymany")


# Import cv2 dla konwersji kolorów
import cv2