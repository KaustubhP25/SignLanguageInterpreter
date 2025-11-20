import cv2
import torch
from config import Config
from webcam import Webcam
from infer import InferenceEngine
from sentence_builder import SentenceBuilder
from overlay import draw_overlay
from tts import TextToSpeech
from models.asl_model import ASLModel

def main():
    cfg = Config()

    # Load model
    model = ASLModel(input_dim=153, num_classes=len(cfg.LABELS), tcn_channels=[128, 256])
    model.load_state_dict(torch.load(cfg.MODEL_PATH, map_location='cpu'))
    model.eval()

    # Initialize inference engine
    engine = InferenceEngine(model=model, device='cpu')

    # Initialize webcam
    webcam = Webcam()

    # Initialize sentence builder + TTS
    sentence_builder = SentenceBuilder(min_interval=cfg.MIN_WORD_INTERVAL,
                                       conf_threshold=cfg.CONFIDENCE_THRESHOLD)
    tts = TextToSpeech(voice=cfg.VOICE)

    print("[INFO] Starting. Press 'q' to quit.")

    while True:
        frame = webcam.read_frame()
        if frame is None:
            continue

        # Predict and extract MediaPipe results
        pred_idx, conf, results = engine.predict(frame)

        # Process prediction into a word sentence

        new_word = sentence_builder.process(Config.LABELS[pred_idx], conf)
        if new_word:
            print("[INFO] New word:", new_word)

        # Draw overlay including sentence
        overlay_frame = draw_overlay(
            frame=frame,
            prediction=pred_idx,
            confidence=conf,
            sentence=sentence_builder.current_sentence,  # always a string
            drawing=webcam.mp_drawing,
            results=results,
            cfg=cfg
        )

        cv2.imshow("Sign Language App", overlay_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):  # reset sentence
            sentence_builder.reset()
            print("[INFO] Sentence reset.")
        elif key == ord('s') and sentence_builder.current_sentence:

            tts.speak(sentence_builder.current_sentence)

    # Cleanup
    webcam.release()
    cv2.destroyAllWindows()
    engine.close()
    print("[INFO] Application closed.")


if __name__ == "__main__":
    main()
