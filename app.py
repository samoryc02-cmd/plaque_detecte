"""Detection de plaques d'immatriculation : YOLO + EasyOCR (Streamlit)."""
import os
import re

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

st.set_page_config(page_title="Detection de plaques", page_icon="🚗", layout="wide")
st.title("Detection et lecture de plaques d'immatriculation")
st.caption("YOLO pour detecter la plaque, EasyOCR pour lire son texte.")


@st.cache_resource(show_spinner="Chargement du modele YOLO...")
def load_detector():
    if os.path.exists("best.pt"):
        weights = "best.pt"
    else:
        weights = hf_hub_download(
            repo_id="DFKonHF/yolov11n_car_plates_detector",
            filename="best_n.pt",
        )
    return YOLO(weights)


@st.cache_resource(show_spinner="Chargement de l'OCR (premiere fois : un peu long)...")
def load_ocr():
    import easyocr
    return easyocr.Reader(["en"], gpu=False)


def preprocess(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if w < 200:
        scale = 200 / max(w, 1)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def clean(text):
    return re.sub(r"[^A-Z0-9\- ]", "", text.upper()).strip()


def analyse(img_bgr, conf, use_ocr):
    detector = load_detector()
    det = detector.predict(img_bgr, conf=conf, verbose=False)[0]
    ocr = load_ocr() if use_ocr else None
    out = img_bgr.copy()
    rows = []
    for box in det.boxes:
        x1, y1, x2, y2 = [max(int(v), 0) for v in box.xyxy[0].tolist()]
        text, oc = "", 0.0
        if ocr is not None:
            crop = img_bgr[y1:y2, x1:x2]
            if crop.size:
                res = ocr.readtext(
                    preprocess(crop),
                    allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-",
                )
                if res:
                    text = clean(" ".join(r[1] for r in res))
                    oc = float(np.mean([r[2] for r in res]))
        label = text or "plaque"
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), 3)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(out, (x1, max(y1 - th - 10, 0)), (x1 + tw + 6, y1), (0, 200, 0), -1)
        cv2.putText(out, label, (x1 + 3, max(y1 - 6, th)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        rows.append({"Plaque": text or "(non lue)",
                     "Confiance detection": round(float(box.conf[0]), 3),
                     "Confiance OCR": round(oc, 3)})
    return out, rows


conf = st.sidebar.slider("Seuil de confiance", 0.05, 0.95, 0.25, 0.05)
use_ocr = st.sidebar.checkbox("Lire le texte de la plaque (OCR)", value=True)
st.sidebar.info("Si l'application manque de memoire, decochez l'OCR : "
                "seule la detection sera faite.")

file = st.file_uploader("Chargez une photo de vehicule", type=["jpg", "jpeg", "png"])
if file:
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    with st.spinner("Analyse en cours..."):
        result, rows = analyse(img, conf, use_ocr)
    c1, c2 = st.columns(2)
    c1.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Image originale",
             use_container_width=True)
    c2.image(cv2.cvtColor(result, cv2.COLOR_BGR2RGB), caption="Resultat",
             use_container_width=True)
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        st.warning("Aucune plaque detectee. Essayez de baisser le seuil de confiance.")
