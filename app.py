"""Space Hugging Face : detection de plaques (YOLO) et lecture (EasyOCR)."""
import os
import re
from dataclasses import dataclass

import cv2
import easyocr
import gradio as gr
import numpy as np
from huggingface_hub import hf_hub_download
from ultralytics import YOLO


@dataclass
class PlateResult:
    bbox: tuple
    det_conf: float
    text: str
    ocr_conf: float


class PlateReader:
    def __init__(self, conf=0.25):
        # Si vous ajoutez votre propre fichier best.pt au Space, il est utilise
        if os.path.exists("best.pt"):
            weights = "best.pt"
        else:
            weights = hf_hub_download(
                repo_id="DFKonHF/yolov11n_car_plates_detector",
                filename="best_n.pt",
            )
        self.detector = YOLO(weights)
        self.conf = conf
        self.ocr = easyocr.Reader(["en"], gpu=False)

    @staticmethod
    def _preprocess(crop):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        if w < 200:
            scale = 200 / max(w, 1)
            gray = cv2.resize(gray, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_CUBIC)
        gray = cv2.bilateralFilter(gray, 9, 75, 75)
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    @staticmethod
    def _clean(text):
        return re.sub(r"[^A-Z0-9\- ]", "", text.upper()).strip()

    def read(self, img_bgr):
        results = []
        det = self.detector.predict(img_bgr, conf=self.conf, verbose=False)[0]
        for box in det.boxes:
            x1, y1, x2, y2 = [max(int(v), 0) for v in box.xyxy[0].tolist()]
            crop = img_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            out = self.ocr.readtext(
                self._preprocess(crop),
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-",
            )
            text = self._clean(" ".join(o[1] for o in out)) if out else ""
            oc = float(np.mean([o[2] for o in out])) if out else 0.0
            results.append(PlateResult((x1, y1, x2, y2), float(box.conf[0]), text, oc))
        return results

    @staticmethod
    def draw(img_bgr, results):
        out = img_bgr.copy()
        for r in results:
            x1, y1, x2, y2 = r.bbox
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), 3)
            label = f"{r.text or '?'} ({r.det_conf:.2f})"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(out, (x1, max(y1 - th - 10, 0)), (x1 + tw + 6, y1),
                          (0, 200, 0), -1)
            cv2.putText(out, label, (x1 + 3, max(y1 - 6, th)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        return out


reader = PlateReader()


def run(img, conf):
    if img is None:
        return None, "Chargez une image."
    reader.conf = conf
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    res = reader.read(bgr)
    out = cv2.cvtColor(reader.draw(bgr, res), cv2.COLOR_BGR2RGB)
    txt = "\n".join(
        f"{r.text or '?'}  (detection {r.det_conf:.2f}, OCR {r.ocr_conf:.2f})"
        for r in res
    )
    return out, txt or "Aucune plaque detectee."


demo = gr.Interface(
    fn=run,
    inputs=[
        gr.Image(type="numpy", label="Image du vehicule"),
        gr.Slider(0.05, 0.95, 0.25, step=0.05, label="Seuil de confiance"),
    ],
    outputs=[gr.Image(label="Resultat"), gr.Textbox(label="Plaques lues")],
    title="Detection de plaques d'immatriculation (YOLO + OCR)",
    description="Chargez une photo de voiture : la plaque est detectee puis lue.",
)

if __name__ == "__main__":
    demo.launch()
