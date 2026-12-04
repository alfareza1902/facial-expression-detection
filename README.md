# Facial Expression Detection

Deteksi ekspresi wajah secara real-time dari webcam. Wajah dideteksi dengan OpenCV Haar Cascade, lalu ekspresinya diklasifikasikan oleh model CNN TensorFlow/Keras yang dilatih pada dataset FER2013.

## Teknologi

Python, OpenCV, TensorFlow/Keras, NumPy, pandas, scikit-learn, Matplotlib/Seaborn.

## Struktur

```
├── src/
│   ├── train_model.py        # Melatih CNN dari FER2013
│   ├── detect_expression.py  # Deteksi ekspresi real-time dari webcam
│   └── utils.py              # Preprocessing wajah dan label emosi
├── haarcascade/              # Detektor wajah Haar Cascade
├── data/fer2013/             # Tempat dataset (tidak disertakan)
├── models/                   # Model hasil training (tidak disertakan)
└── requirements.txt
```

## Step to reproduce

Prasyarat: Python 3.9 sampai 3.11 (didukung TensorFlow) dan webcam.

1. Clone repository dan install dependensi:

   ```bash
   git clone https://github.com/alfareza1902/facial-expression-detection.git
   cd facial-expression-detection
   python -m venv .venv
   .venv\Scripts\activate        # Windows (Linux/macOS: source .venv/bin/activate)
   pip install -r requirements.txt
   ```

2. Unduh dataset **FER2013 versi folder gambar** dari [Kaggle (msambare/fer2013)](https://www.kaggle.com/datasets/msambare/fer2013). Ekstrak, lalu susun seperti ini (folder `test` dari Kaggle diganti nama menjadi `val`):

   ```
   data/fer2013/
   ├── train/  angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/
   └── val/    angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/
   ```

   Dataset tidak disertakan di repository karena ukurannya besar.

3. Latih model (menghasilkan `models/expression_model.h5`):

   ```bash
   python src/train_model.py
   ```

4. Jalankan deteksi real-time dari folder root project:

   ```bash
   python src/detect_expression.py
   ```

   Tekan `q` untuk keluar.
