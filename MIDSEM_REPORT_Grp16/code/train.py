import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import seaborn as sns

from data_pipeline import load_and_preprocess_data, get_frames
from model import create_model

def plot_learning_curve(history, epochs, output_dir):
    # Plot training & validation accuracy values
    epoch_range = range(1, epochs + 1)
    
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epoch_range, history.history['accuracy'])
    plt.plot(epoch_range, history.history['val_accuracy'])
    plt.title('Model accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Val'], loc='upper left')
    
    # Plot training & validation loss values
    plt.subplot(1, 2, 2)
    plt.plot(epoch_range, history.history['loss'])
    plt.plot(epoch_range, history.history['val_loss'])
    plt.title('Model loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Val'], loc='upper left')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_history.png'))
    print(f"Training history plot saved to {os.path.join(output_dir, 'training_history.png')}")

def train_and_export():
    print("Loading data...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, 'WISDM_ar_v1.1_raw.txt')
    scaled_X, label_encoder = load_and_preprocess_data(data_path)
    
    Fs = 20
    frame_size = Fs * 4 # 80
    hop_size = Fs * 2 # 40
    
    print("Extracting frames...")
    X, y = get_frames(scaled_X, frame_size, hop_size)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
    
    X_train = X_train.reshape(-1, 80, 3) 
    X_test = X_test.reshape(-1, 80, 3)
    
    print("Creating model...")
    model = create_model(input_shape=(80, 3))
    
    epochs = 250
    print(f"Training model for {epochs} epochs...")
    history = model.fit(X_train, y_train, epochs=epochs, validation_data=(X_test, y_test), verbose=1)
    
    output_dir = os.path.join(os.path.dirname(script_dir), 'outputs')
    os.makedirs(output_dir, exist_ok=True)
    plot_learning_curve(history, len(history.history['loss']), output_dir)
    
    # Make predictions and plot confusion matrix
    print("Generating confusion matrix...")
    y_pred = np.argmax(model.predict(X_test), axis=1)
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_, cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'))
    print(f"Confusion matrix saved to {os.path.join(output_dir, 'confusion_matrix.png')}")
    
    print("Converting model to TFLite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    
    tflite_path = os.path.join(script_dir, "HAR.tflite")
    open(tflite_path, "wb").write(tflite_model)
    basic_model_size = os.path.getsize(tflite_path)
    print("Model is %d bytes" % basic_model_size)
    
    # Save as header file format
    c_array = ', '.join(map(lambda x: f"0x{x:02x}", tflite_model))
    header_file_path = os.path.join(script_dir, "model.h")
    with open(header_file_path, 'w') as f:
        f.write("const unsigned char model[] = {\n")
        f.write(c_array)
        f.write("\n};\n")
    print(f"Header file saved at {os.path.abspath(header_file_path)}")

if __name__ == '__main__':
    train_and_export()
