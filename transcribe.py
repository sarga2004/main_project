import whisper

# load Whisper model
#uvicorn main:app --host 0.0.0.0 --port 8000 --reload

model = whisper.load_model("base")   # try "small" or "medium" for better accuracy

# transcribe Malayalam WAV file
result = model.transcribe("malayalam_clip.mp3", language="ml")

print("Detected Language:", result["language"])
print("Transcription:\n", result["text"])
