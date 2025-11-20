import time

class SentenceBuilder:
    def __init__(self, min_interval=4.0, conf_threshold=0.4):
        """
        Args:
            min_interval (float): Minimum seconds between accepting new words
            conf_threshold (float): Minimum confidence to accept prediction
        """
        self.min_interval = min_interval
        self.conf_threshold = conf_threshold

        self.last_word_time = 0
        self.last_word = None
        self.current_sentence = ""

    def process(self, predicted_label, confidence):
        """
        Decide whether to add a new word or ignore it based on confidence
        and cooldown.
        Returns:
            new_word (str) if accepted, None otherwise
        """
        now = time.time()

        # Reject low confidence predictions
        if confidence < self.conf_threshold:
            return None

        # Reject repeated predictions in cooldown period
        if now - self.last_word_time < self.min_interval:
            return None

        # Accept new word
        self.last_word_time = now
        self.last_word = predicted_label

        # Append to sentence
        if self.current_sentence:
            self.current_sentence += " " + predicted_label
        else:
            self.current_sentence = predicted_label

        return predicted_label

    def reset(self):
        """Reset sentence after speaking."""
        self.current_sentence = ""
        self.last_word = None
        self.last_word_time = 0
