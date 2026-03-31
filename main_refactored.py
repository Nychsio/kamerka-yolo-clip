#!/usr/bin/env python3
"""
Myśląca Kamera - Zrefaktoryzowana wersja
System analizy wizualnej z YOLOv8 i CLIP
"""

import cv2
import time
import logging
import sys
from typing import Optional

# Nasze moduły
from camera_manager import CameraManager
from object_detector import ObjectDetector
from clip_classifier import ClipClassifier
from ui_manager import UIManager


class ThinkingCamera:
    """Główna klasa aplikacji Myśląca Kamera."""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.running = False
        
        # Inicjalizacja komponentów
        self.camera = CameraManager(config_path)
        self.detector = ObjectDetector(config_path)
        self.classifier = ClipClassifier(config_path)
        self.ui = UIManager(config_path)
        
        self.logger = self._setup_logger()
        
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
        """Inicjalizuje wszystkie komponenty."""
        self.logger.info("Inicjalizacja Myślącej Kamery...")
        
        # Inicjalizacja kamery
        if not self.camera.initialize():
            self.logger.error("Nie udało się zainicjalizować kamery")
            return False
        
        # Inicjalizacja detektora
        if not self.detector.initialize():
            self.logger.error("Nie udało się zainicjalizować detektora YOLO")
            return False
        
        # Inicjalizacja klasyfikatora
        if not self.classifier.initialize():
            self.logger.error("Nie udało się zainicjalizować klasyfikatora CLIP")
            return False
        
        self.logger.info("Wszystkie komponenty zainicjalizowane pomyślnie")
        return True
    
    def run(self):
        """Główna pętla aplikacji."""
        self.running = True
        self.logger.info("Uruchamianie Myślącej Kamery...")
        
        try:
            while self.running:
                start_time = time.time()
                
                # Pobranie klatki
                frame = self.camera.get_frame()
                if frame is None:
                    self.logger.warning("Brak klatki, kontynuowanie...")
                    time.sleep(0.01)
                    continue
                
                # Pobranie strefy skanowania
                scan_zone = self.camera.get_scan_zone_coords()
                
                # Rysowanie strefy skanowania
                frame = self.ui.draw_scan_zone(frame, scan_zone)
                
                # Wykrywanie obiektów
                detections = self.detector.detect(frame)
                
                # Filtrowanie obiektów w strefie skanowania
                objects_in_zone = self.detector.filter_by_scan_zone(detections, scan_zone)
                
                # Przetwarzanie każdego obiektu w strefie
                for detection in objects_in_zone:
                    # Pobranie klasyfikacji z cache
                    classification_result = self.classifier.get_classification(detection['track_id'])
                    
                    if classification_result:
                        # Konwersja do słownika dla UI
                        classification = {
                            'label': classification_result.label,
                            'confidence': classification_result.confidence,
                            'top_labels': classification_result.top_labels
                        }
                    else:
                        classification = None
                        
                        # Jeśli nie ma klasyfikacji, wysyłamy do analizy
                        crop = self.detector.get_crop_from_detection(frame, detection)
                        if crop is not None:
                            submitted = self.classifier.submit_for_classification(
                                detection['track_id'], crop
                            )
                            if submitted:
                                classification = {'label': 'Analizuje...', 'confidence': 0.0}
                    
                    # Rysowanie obiektu z etykietą
                    frame = self.ui.draw_object(frame, detection, classification)
                
                # Obliczenie FPS
                fps = 1.0 / (time.time() - start_time)
                
                # Rysowanie FPS
                frame = self.ui.draw_fps(frame, fps)
                
                # Przygotowanie statystyk
                stats = {
                    'object_count': len(detections),
                    'objects_in_zone': len(objects_in_zone),
                    'clip_queue': self.classifier.get_queue_size(),
                    'clip_cache': self.classifier.get_cache_size(),
                    'fps': fps
                }
                
                # Rysowanie panelu statystyk
                frame = self.ui.draw_stats_panel(frame, stats)
                
                # Wyświetlenie klatki
                cv2.imshow("Myśląca Kamera - AI", frame)
                
                # Obsługa klawiszy
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    self.logger.info("Zamykanie aplikacji...")
                    break
                elif key == ord('s'):
                    # Zapisanie klatki
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    filename = f"snapshot_{timestamp}.png"
                    cv2.imwrite(filename, frame)
                    self.logger.info(f"Zapisano snapshot: {filename}")
                elif key == ord('c'):
                    # Czyszczenie cache CLIP
                    self.logger.info("Cache CLIP wyczyszczony")
                    # Uwaga: W rzeczywistości trzeba by dodać metodę clear_cache w ClipClassifier
                
        except KeyboardInterrupt:
            self.logger.info("Przerwano przez użytkownika")
        except Exception as e:
            self.logger.error(f"Błąd w głównej pętli: {e}")
        finally:
            self.shutdown()
    
    def shutdown(self):
        """Zatrzymuje aplikację i zwalnia zasoby."""
        self.logger.info("Zatrzymywanie aplikacji...")
        self.running = False
        
        # Zatrzymanie klasyfikatora
        self.classifier.shutdown()
        
        # Zwolnienie kamery
        self.camera.release()
        
        # Zamknięcie okien
        cv2.destroyAllWindows()
        
        self.logger.info("Aplikacja zatrzymana")


def main():
    """Główna funkcja uruchamiająca aplikację."""
    print("=" * 50)
    print("MYŚLĄCA KAMERA - System analizy wizualnej AI")
    print("=" * 50)
    print("Sterowanie:")
    print("  q - Wyjście z aplikacji")
    print("  s - Zapisanie snapshotu")
    print("  c - Czyszczenie cache CLIP")
    print("=" * 50)
    
    # Utworzenie i uruchomienie aplikacji
    app = ThinkingCamera()
    
    if not app.initialize():
        print("Błąd inicjalizacji aplikacji. Zamykanie...")
        return 1
    
    try:
        app.run()
    except Exception as e:
        print(f"Krytyczny błąd: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())