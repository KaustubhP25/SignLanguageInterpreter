class Config:
    # Camera settings
    CAMERA_ID = 0
    CAMERA_INDEX = 0
    FRAME_WIDTH = 640
    FRAME_HEIGHT = 480

    # Model settings
    MODEL_PATH = "models/asl_model.pth"   # or .pt depending on your engine
    CONFIDENCE_THRESHOLD = 0.40            # minimum confidence for accepting a word
    MIN_WORD_INTERVAL = 0.8                # seconds before accepting a new word

    # TTS
    VOICE = None                           # None = system default
    TTS_TRIGGER_SECONDS = 3.0              # speak after 3 sec inactivity

    # Drawing settings
    SHOW_CONFIDENCE_BAR = True
    CONF_BAR_WIDTH = 200
    CONF_BAR_HEIGHT = 20

    LABELS = ["hello", "yes", "No", "thanks","Okay","Love","Please","Happy","you","Stop"]
    NUM_CLASSES = len(LABELS)