import librosa
import numpy as np
import os

DATASET_PATH = "free-spoken-digit-dataset/recordings"

def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=16000)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    return np.mean(mfcc.T, axis=0)  # average over time

X, y = [], []

for file in os.listdir(DATASET_PATH):
    if file.endswith(".wav"):
        label = int(file.split("_")[0])  # filename like "3_george_45.wav"
        features = extract_features(os.path.join(DATASET_PATH, file))
        X.append(features)
        y.append(label)

X = np.array(X)
y = np.array(y)

print("Feature shape:", X.shape)
print("Labels shape:", y.shape)


import librosa
import numpy as np
import os

DATASET_PATH = "free-spoken-digit-dataset/recordings"

def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=16000)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    return np.mean(mfcc.T, axis=0)  # average over time

X, y = [], []

for file in os.listdir(DATASET_PATH):
    if file.endswith(".wav"):
        label = int(file.split("_")[0])  # filename like "3_george_45.wav"
        features = extract_features(os.path.join(DATASET_PATH, file))
        X.append(features)
        y.append(label)

X = np.array(X)
y = np.array(y)

print("Feature shape:", X.shape)
print("Labels shape:", y.shape)

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=100)
clf.fit(X_train, y_train)

print("Accuracy:", clf.score(X_test, y_test))

test_file = os.path.join(DATASET_PATH, "5_jackson_0.wav")  # example file
features = extract_features(test_file).reshape(1, -1)
prediction = clf.predict(features)
print("Predicted digit by test case:", prediction[0])

test_file2 = "my_digit.wav"  # your recorded file
features2 = extract_features(test_file2).reshape(1, -1)
prediction2 = clf.predict(features2)
print("Predicted digit by you:", prediction2[0])


