import sounddevice as sd
import soundfile as sf

filename = "my_digit.wav"  # name of file to save
duration = 2  # seconds of recording
samplerate = 16000  # Hz

print("🎤 Recording... Speak a digit!")
audio = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype='float32')
sd.wait()  # wait until recording is finished
sf.write(filename, audio, samplerate)
print(f"✅ Saved recording as {filename}")
