import pandas as pd
import numpy as np
import scipy.stats as stats
from sklearn.preprocessing import StandardScaler, LabelEncoder

def load_and_preprocess_data(filepath='WISDM_ar_v1.1_raw.txt'):
    file = open(filepath)
    lines = file.readlines()
    
    processedList = []
    for i, line in enumerate(lines):
        try:
            line = line.split(',')
            last = line[5].split(';')[0].strip()
            if last == '':
                break
            temp = [line[0], line[1], line[2], line[3], line[4], last]
            processedList.append(temp)
        except:
            pass

    columns = ['user', 'activity', 'time', 'x', 'y', 'z']
    data = pd.DataFrame(data=processedList, columns=columns)
    data['x'] = data['x'].astype('float')
    data['y'] = data['y'].astype('float')
    data['z'] = data['z'].astype('float')
    
    df = data.drop(['user', 'time'], axis=1).copy()
    
    # Create subsets of the data for balancing
    activities = ['Walking', 'Jogging', 'Upstairs', 'Downstairs', 'Sitting', 'Standing']
    frames = []
    # Using 3555 per class to match origin notebook
    for act in activities:
        frames.append(df[df['activity'] == act].head(3555).copy())
    
    balanced_data = pd.concat(frames, ignore_index=True)
    
    label = LabelEncoder()
    balanced_data['label'] = label.fit_transform(balanced_data['activity'])
    
    X = balanced_data[['x', 'y', 'z']]
    y = balanced_data['label']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    scaled_X = pd.DataFrame(data=X_scaled, columns=['x', 'y', 'z'])
    scaled_X['label'] = y.values
    
    return scaled_X, label

def get_frames(df, frame_size, hop_size):
    N_FEATURES = 3
    frames = []
    labels = []
    
    for i in range(0, len(df) - frame_size, hop_size):
        x = df['x'].values[i: i + frame_size]
        y = df['y'].values[i: i + frame_size]
        z = df['z'].values[i: i + frame_size]

        # Retrieve the used label
        # Use keepdims=True to handle newer SciPy versions and avoid deprecation warnings if any
        try:
            label = stats.mode(df['label'][i: i + frame_size], keepdims=True)[0][0]
        except TypeError:
            label = stats.mode(df['label'][i: i + frame_size])[0][0]
            
        frames.append([x, y, z])
        labels.append(label)

    # Reshape
    frames = np.asarray(frames).reshape(-1, frame_size, N_FEATURES)
    labels = np.asarray(labels)

    return frames, labels
