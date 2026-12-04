# Facial Expression Detection

Deteksi ekspresi wajah secara real-time dari webcam menggunakan OpenCV (Haar Cascade) dan model CNN TensorFlow/Keras yang dilatih pada dataset FER2013.

## Struktur
- `src/train_model.py` — melatih model dari dataset FER2013
- `src/detect_expression.py` — deteksi ekspresi real-time dari webcam
- `src/utils.py` — preprocessing wajah dan daftar label emosi
- `haarcascade/` — detektor wajah Haar Cascade

## Cara menjalankan
1. Install dependensi: `pip install -r requirements.txt`
2. Unduh dataset **FER2013** (`fer2013.csv`) dari Kaggle dan letakkan di `data/fer2013/` (tidak disertakan di repo karena ukurannya ~300 MB).
3. Latih model: `python src/train_model.py` (menghasilkan `models/expression_model.h5`)
4. Jalankan deteksi: `python src/detect_expression.py`
