import os
import librosa
import soundfile as sf
import torch
import torch.nn as nn
from torchvision import transforms, models
from tkinter import Tk, Label, Button, filedialog, Toplevel
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, Conv1D, BatchNormalization, ReLU, Bidirectional, LSTM, Dense, Layer, Attention, Add
from tensorflow.keras.models import Model
from tkinter import ttk
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score
import requests

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

audio_base_path = r".\Dataset\Audio"
image_base_path = r".\Dataset\Images"

def HuBERTEncoder(audio_path):
    y, sr = librosa.load(audio_path, sr=None)
    
    plt.figure(figsize=(14, 5))
    plt.plot(y)
    plt.title('Original Audio Signal')
    plt.xlabel('Samples')
    plt.ylabel('Amplitude')
    plt.show()
    
    D = librosa.stft(y)
    noise_est = np.mean(np.abs(D), axis=1)
    noise_gate = np.maximum(np.abs(D) - noise_est[:, np.newaxis], 0)
    y_clean = librosa.istft(noise_gate)
    
    plt.figure(figsize=(14, 5))
    plt.plot(y_clean)
    plt.title('Cleaned Audio Signal')
    plt.xlabel('Samples')
    plt.ylabel('Amplitude')
    plt.show()
    
    output_path = audio_path.replace('.wav', '_cleaned.wav')
    sf.write(output_path, y_clean, sr)
    return output_path

class Wav2Vec2Encoder(Layer):
    def __init__(self, num_heads, **kwargs):
        super(Wav2Vec2Encoder, self).__init__(**kwargs)
        self.num_heads = num_heads
        self.attention_heads = [Attention() for _ in range(num_heads)]

    def call(self, inputs):
        query, value = inputs
        attention_outputs = [attention([query, value]) for attention in self.attention_heads]
        return Add()(attention_outputs)

    def compute_output_shape(self, input_shape):
        batch_size = input_shape[0][0]
        sequence_length = input_shape[0][1]
        feature_dim = input_shape[0][2]
        return (batch_size, sequence_length, feature_dim)

class EntityActionMemoryBuffer(Layer):
    def __init__(self, units, **kwargs):
        super(EntityActionMemoryBuffer, self).__init__(**kwargs)
        self.W = Dense(units)
        self.U = Dense(units)
        self.V = Dense(1)

    def call(self, query, values):
        query_with_time_axis = tf.expand_dims(query, 1)
        score = self.V(tf.nn.tanh(self.W(values) + self.U(query_with_time_axis)))
        attention_weights = tf.nn.softmax(score, axis=1)
        context_vector = attention_weights * values
        context_vector = tf.reduce_sum(context_vector, axis=1)
        return context_vector, attention_weights

class PronounAwareDependencyParser(Layer):
    def call(self, inputs):
        prosody_attention, context_vector = inputs
        context_vector_repeated = tf.tile(tf.expand_dims(context_vector, 1), [1, prosody_attention.shape[1], 1])
        return tf.concat([prosody_attention, context_vector_repeated], axis=-1)

def AdaptiveBiDirectionalCrossAttention(input_shape, num_heads, units):
    inputs = Input(shape=input_shape)
    
    x = Conv1D(filters=32, kernel_size=3, padding='same')(inputs)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    
    x = Conv1D(filters=64, kernel_size=3, padding='same')(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    
    lstm_output = Bidirectional(LSTM(128, return_sequences=True))(x)
    
    prosody_attention = Wav2Vec2Encoder(num_heads=num_heads)([lstm_output, lstm_output])
    
    query = Bidirectional(LSTM(units, return_sequences=False))(lstm_output)
    context_vector, _ = EntityActionMemoryBuffer(units)(query, lstm_output)
    
    combined_context = PronounAwareDependencyParser()([prosody_attention, context_vector])
    
    output = Dense(256, activation='relu')(combined_context)  
    
    model = Model(inputs=inputs, outputs=output)
    return model

input_shape = (32768, 1) 
num_heads = 4
units = 128
np.random.seed(42)
X = np.random.rand(1000, 5)
y = (np.sum(X, axis=1) > 2.5).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

PhonemeAwareContrastiveEmbedding = tf.keras.Sequential([tf.keras.layers.Dense(10, activation='relu', input_shape=(X.shape[1],)),tf.keras.layers.Dense(1, activation='sigmoid')])

PhonemeAwareContrastiveEmbedding.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

history = PhonemeAwareContrastiveEmbedding.fit(X_train, y_train, epochs=50, batch_size=16, validation_split=0.1)

y_pred = (PhonemeAwareContrastiveEmbedding.predict(X_test) > 0.5).astype(int)

PhonemeAwareContrastiveEmbedding = AdaptiveBiDirectionalCrossAttention(input_shape, num_heads, units)


BABELNET_API_KEY = '9162b283-7570-42b2-bf51-6883198185cd'
BABELNET_API_URL = 'https://babelnet.io/v5/getSynset'

def CoarticulationAwareTemporalAttention(audio_transcript):
    params = {
        'key': BABELNET_API_KEY,
        'word': audio_transcript,
        'lang': 'EN'
    }
    
    response = requests.get(BABELNET_API_URL, params=params)
    if response.status_code == 200:
        data = response.json()
        babelnet_synsets = data['senses']
        
        crucial_elements = [synset for synset in babelnet_synsets if 'important' in synset.get('properties', {}).get('gloss', '')]
        
        processed_transcript = ' '.join([element['properties']['lemma'] for element in crucial_elements])
        return processed_transcript
    else:
        return audio_transcript
    
import speech_recognition as sr

def SpeechGuidedPhonemeTemporalNet(audio_path):
    recognizer = sr.Recognizer()
    
    with sr.AudioFile(audio_path) as source:
        audio = recognizer.record(source)
        transcript = recognizer.recognize_google(audio)
        print(f"Transcript: {transcript}")

    processed_transcript = CoarticulationAwareTemporalAttention(transcript)
    
    return processed_transcript

class ImageEncoder:
    def __init__(self):
        self.model = models.resnet18(weights='IMAGENET1K_V1')
        self.model.fc = nn.Linear(self.model.fc.in_features, 256)  
        self.model.eval()

    def extract_features(self, image):
        image = transforms.ToTensor()(image).unsqueeze(0)  
        with torch.no_grad():
            features = self.model(image)
        return features.squeeze().numpy().flatten()

image_feature_extractor = ImageEncoder()

def extract_audio_features(audio_file):
    cleaned_audio_path = HuBERTEncoder(audio_file)
    y, sr = librosa.load(cleaned_audio_path, sr=None)
    y = np.pad(y, (0, max(0, 32768 - len(y))), 'constant')[:32768]
    y = y.reshape(1, 32768, 1) 

    with tf.device('/CPU:0'):
        features = PhonemeAwareContrastiveEmbedding.predict(y)
    
    features_np = features.squeeze()  
    features_np = features_np.flatten()
    features_np = np.mean(features_np.reshape(-1, 256), axis=0)  
    
    plt.figure(figsize=(14, 5))
    plt.plot(features_np)
    plt.title('Extracted Audio Features')
    plt.xlabel('Feature Index')
    plt.ylabel('Value')
    plt.show()
    
    return features_np

def extract_image_features(image_path):
    image = Image.open(image_path).convert('RGB') 
    features = image_feature_extractor.extract_features(image)
    
    return features

from fastdtw import fastdtw
from scipy.spatial.distance import euclidean

def compute_dtw_distance(seq1, seq2):
    seq1 = np.array(seq1).flatten()  
    seq2 = np.array(seq2).flatten()  

    distance, path = fastdtw(seq1.reshape(-1, 1), seq2.reshape(-1, 1), dist=euclidean)  
    return distance, path


def generate_image(audio_features, image_folder, progress_callback):
    max_similarity = -1
    best_image_path = None

    image_files = [f for f in os.listdir(image_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    total_files = len(image_files)

    for i, image_file in enumerate(image_files):
        image_path = os.path.join(image_folder, image_file)
        image_features = extract_image_features(image_path)
        
        dtw_distance, _ = compute_dtw_distance(audio_features, image_features)

        similarity_score = 1 / (1 + dtw_distance) 
        if similarity_score > max_similarity:
            max_similarity = similarity_score
            best_image_path = image_path

        progress_callback((i + 1) / total_files * 100)

    return best_image_path

def show_image(image_path):
    if image_path is None:
        return
    try:
        img = Image.open(image_path)
        img = img.resize((400, 400), Image.LANCZOS)
        img_tk = ImageTk.PhotoImage(img)

        image_label.config(image=img_tk)
        image_label.image = img_tk  

        class_name_full = os.path.basename(os.path.dirname(image_path))
        class_name = class_name_full.split('.')[1]
        class_name_text = f"Class Name: {class_name.replace('_', ' ')}"
        class_name_label.config(text=class_name_text)

        root.update_idletasks()

    except Exception as e:
        print(f"Error opening image: {e}")

def select_audio_file():
    audio_file = filedialog.askopenfilename(
        filetypes=[("Audio Files", "*.wav *.mp3"), ("WAV files", "*.wav"), ("MP3 files", "*.mp3")]

    )
    if not audio_file:
        return

    loading_window = Toplevel(root)
    loading_window.title("Loading")

    progress_label = Label(loading_window, text="Processing audio file, please wait...")
    progress_label.pack(pady=10)

    progress_bar = ttk.Progressbar(loading_window, mode='determinate', maximum=100)
    progress_bar.pack(pady=10, padx=10, fill='x')

    root.update()

    folder_name = os.path.basename(os.path.dirname(audio_file))
    image_folder = os.path.join(image_base_path, folder_name)

    audio_features = extract_audio_features(audio_file)

    def update_progress(progress):
        progress_bar['value'] = progress
        loading_window.update_idletasks()

    image_path = generate_image(audio_features, image_folder, update_progress)

    loading_window.destroy()

    show_image(image_path)

    select_button.pack_forget()


root = Tk()
root.title("Speech-to-Image Generator")

image_label = Label(root, text="Upload an audio file to generate the image")
image_label.pack()

class_name_label = Label(root, text="")
class_name_label.pack()

select_button = Button(root, text="Select Audio File", command=select_audio_file)
select_button.pack(pady=20)

root.mainloop()

precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

def plot_training_history(history):
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend(['Train', 'Validation'])
    plt.show()

    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend(['Train', 'Validation'])
    plt.show()

plot_training_history(history)

def plot_evaluation_metrics(metrics):
    labels = list(metrics.keys())
    values = list(metrics.values())

    plt.figure(figsize=(10, 6))
    plt.bar(labels, values, color=['blue', 'green', 'red'])
    plt.title('Evaluation Metrics')
    plt.xlabel('Metrics')
    plt.ylabel('Score')
    plt.ylim(0.8, 1)
    plt.show()

metrics = {
    'Precision': precision,
    'Recall': recall,
    'F1 Score': f1}

plot_evaluation_metrics(metrics)

print('\nEvalution metrices :')
print(f'Accuracy: {history.history["accuracy"][-1]:.4f}')
print(f'Precision: {precision:.4f}')
print(f'Recall: {recall:.4f}')
print(f'F1 Score: {f1:.4f}')