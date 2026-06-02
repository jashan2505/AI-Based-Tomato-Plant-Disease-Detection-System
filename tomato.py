# =============================
# IMPORT LIBRARIES
# =============================
import numpy as np
import matplotlib.pyplot as plt
import os

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# =============================
# DATASET PATH (TOMATO ONLY)
# =============================
dataset_path = r"C:\Users\Acer\Documents\plant_tomato_dataset"

if not os.path.exists(dataset_path):
    print("Dataset not found!")
    exit()

print("Dataset loaded successfully!")

# =============================
# PARAMETERS
# =============================
IMG_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 15

# =============================
# DATA GENERATOR
# =============================
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

train_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

print("Classes:", train_data.class_indices)
num_classes = len(train_data.class_indices)

# =============================
# MODEL
# =============================
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE,IMG_SIZE,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),

    Dense(256, activation='relu'),
    Dropout(0.5),

    Dense(num_classes, activation='softmax')
])

# =============================
# COMPILE
# =============================
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# =============================
# TRAIN
# =============================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS
)

# =============================
# PLOTS
# =============================
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.legend()
plt.title("Accuracy")
plt.show()

plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.legend()
plt.title("Loss")
plt.show()

# =============================
# CONFUSION MATRIX
# =============================
pred = model.predict(val_data)
pred_classes = np.argmax(pred, axis=1)

true_classes = val_data.classes
class_labels = list(val_data.class_indices.keys())

cm = confusion_matrix(true_classes, pred_classes)

sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=class_labels,
            yticklabels=class_labels)
plt.title("Confusion Matrix")
plt.show()

# =============================
# REPORT
# =============================
print(classification_report(true_classes, pred_classes, target_names=class_labels))

# =============================
# SAVE MODEL
# =============================
model.save("plant_disease_model_tomato.h5")
print("Model saved successfully!")
