import os
import shutil
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# === Step 1: Flatten the dataset to make each stage its own class ===
SRC_DIR = "Multi_Cancer"
FLAT_DIR = "Flattened_Cancer_Stages"
IMG_SIZE = (128, 128)

# Clean up and re-create flattened directory
if os.path.exists(FLAT_DIR):
    shutil.rmtree(FLAT_DIR)
os.makedirs(FLAT_DIR, exist_ok=True)

for root, dirs, files in os.walk(SRC_DIR):
    if any(file.lower().endswith(('.jpg', '.jpeg', '.png')) for file in files):
        rel_path = os.path.relpath(root, SRC_DIR)
        parts = rel_path.split(os.sep)
        if len(parts) == 2:
            cancer_type, stage = parts
            class_name = f"{cancer_type}_{stage}".replace(" ", "_")
            class_dir = os.path.join(FLAT_DIR, class_name)
            os.makedirs(class_dir, exist_ok=True)
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    shutil.copy2(os.path.join(root, file), os.path.join(class_dir, file))

# === Step 2: Load data ===
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_gen = datagen.flow_from_directory(
    FLAT_DIR,
    target_size=IMG_SIZE,
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val_gen = datagen.flow_from_directory(
    FLAT_DIR,
    target_size=IMG_SIZE,
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# === Step 3: Build model ===
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(train_gen.num_classes, activation='softmax')
])

model.compile(optimizer=Adam(learning_rate=1e-4), loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train_gen, validation_data=val_gen, epochs=30)

# === Step 4: Save model and labels ===
os.makedirs("model", exist_ok=True)
model.save("model/trained_model.keras")  # Use .keras format to avoid .h5 config issues

# Save class_indices
with open("model/class_indices.txt", "w") as f:
    for label, idx in train_gen.class_indices.items():
        parts = label.split("_")
        cancer_type = parts[0].replace("_", " ")
        stage = "_".join(parts[1:]).replace("_", " ")
        f.write(f"{idx}:{cancer_type}|{stage}\n")
