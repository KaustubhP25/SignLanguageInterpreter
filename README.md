Desktop ASL Sign-Language Interpreter

Pose-based · Real-time · Trainable · Offline TTS

This project is a desktop Python application that translates ASL (American Sign Language) into text, emojis, and speech in real-time.
It uses MediaPipe Holistic for landmark extraction and a temporal deep-learning model (TCN / Bi-LSTM with attention / Transformer Encoder) for continuous sign recognition.

The system supports:

✔ Real-time webcam inference (20+ FPS)
✔ ASL dataset preprocessing (WLASL / MS-ASL / ASLLVD)
✔ Model training & evaluation (signer-independent splits)
✔ Adding new gestures through a guided capture tool
✔ Offline speech synthesis (pyttsx3)
✔ Emoji mapping for expressive output

Using pip
python -m venv venv
source venv/bin/activate   # (Linux/Mac)
venv\Scripts\activate      # (Windows)

pip install -r requirements.txt


asl-desktop-interpreter/
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── app/
│   │   ├── main.py
│   │   ├── gui.py
│   │   ├── infer.py
│   │   ├── mediapipe_wrapper.py
│   │   ├── overlay.py
│   │   ├── sentence_builder.py
│   │   └── tts.py
│   │
│   ├── data/
│   │   ├── download_scripts/
│   │   ├── preprocessing.py
│   │   ├── extract_landmarks.py
│   │   ├── normalize.py
│   │   ├── augment.py
│   │   └── dataset_utils.py
│   │
│   ├── models/
│   │   ├── tcn.py
│   │   ├── bilstm_attention.py
│   │   ├── transformer_encoder.py
│   │   ├── heads.py
│   │   └── export.py
│   │
│   ├── train/
│   │   ├── train.py
│   │   ├── config.yaml
│   │   ├── dataset_splits.py
│   │   └── eval.py
│   │
│   ├── tools/
│   │   ├── collect_custom_gesture.py
│   │   ├── finetune.py
│   │   └── tests/
│   │       ├── test_preprocessing.py
│   │       ├── test_landmark_extraction.py
│   │       └── test_end_to_end.py
│   │
│   └── utils/
│       ├── metrics.py
│       ├── wandb_logger.py
│       ├── checkpoint.py
│       └── visualization.py
│
├── tools_docs/
│   ├── emoji_mapping.json
│   └── example_config.yaml
│
└── docs/
    ├── PREPROCESS.md
    ├── TRAINING.md
    ├── INFERENCE.md
    └── ADD_NEW_GESTURE.md