import pyttsx3

class TextToSpeech:
    def __init__(self, voice=None):
        self.engine = pyttsx3.init()
        if voice:
            self.engine.setProperty('voice', voice)

    def speak(self, text):
        self.engine.say(text)
        self.engine.runAndWait()
