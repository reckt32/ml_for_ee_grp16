import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.layers import Conv1D, MaxPooling1D
from tensorflow.keras.optimizers import Adam

def create_model(input_shape=(80, 3), num_classes=6):
    model = Sequential()
    
    model.add(Conv1D(32, 2, activation='relu', input_shape=input_shape))
    model.add(Dropout(0.1))
    model.add(MaxPooling1D(2))
    
    model.add(Conv1D(64, 2, activation='relu'))
    model.add(Dropout(0.2))
    model.add(MaxPooling1D(2))
    
    model.add(Flatten())
    
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.5))
    
    model.add(Dense(num_classes, activation='softmax'))
    
    model.compile(optimizer=Adam(learning_rate=0.003), 
                  loss='sparse_categorical_crossentropy', 
                  metrics=['accuracy'])
    
    return model
