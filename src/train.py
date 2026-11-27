import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers


def build_cnn(input_shape, num_classes):
    return keras.Sequential([
        layers.Input(shape=input_shape),
        layers.RandomRotation(0.08, fill_mode="constant", fill_value=0.0),
        layers.RandomTranslation(0.12, 0.12, fill_mode="constant", fill_value=0.0),
        layers.RandomZoom(0.12, fill_mode="constant", fill_value=0.0),

        layers.Conv2D(32, (3, 3), padding="same", use_bias=False, name="conv1"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3, 3), padding="same", use_bias=False, name="conv2"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(128, (3, 3), padding="same", use_bias=False, name="conv3"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ])


def get_callbacks(save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
        keras.callbacks.ModelCheckpoint(save_path, monitor="val_accuracy", save_best_only=True),
    ]


def train_mnist():
    (x_tr, y_tr), (x_te, y_te) = keras.datasets.mnist.load_data()
    x_tr = x_tr.astype("float32")[..., None] / 255.0
    x_te = x_te.astype("float32")[..., None] / 255.0
    m = build_cnn((28, 28, 1), 10)
    m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    m.fit(x_tr, y_tr, validation_data=(x_te, y_te), epochs=25, batch_size=128,
          callbacks=get_callbacks("models/mnist_cnn.keras"))


def train_shapes(data_dir="data/shapes"):
    tr = keras.utils.image_dataset_from_directory(
        os.path.join(data_dir, "train"), color_mode="grayscale", image_size=(64, 64),
        batch_size=64, class_names=["circle", "rectangle", "triangle"],
    ).map(lambda x, y: (x / 255.0, y))
    te = keras.utils.image_dataset_from_directory(
        os.path.join(data_dir, "test"), color_mode="grayscale", image_size=(64, 64),
        batch_size=64, class_names=["circle", "rectangle", "triangle"],
    ).map(lambda x, y: (x / 255.0, y))
    m = build_cnn((64, 64, 1), 3)
    m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    m.fit(tr, validation_data=te, epochs=25, callbacks=get_callbacks("models/shapes_cnn.keras"))


def train_az(csv_path="data/A_Z Handwritten Data.csv"):
    df = pd.read_csv(csv_path, dtype=np.uint8)
    y = df.iloc[:, 0].values.astype(np.int32)
    x = df.iloc[:, 1:].values.reshape(-1, 28, 28, 1)
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.15, stratify=y, random_state=42)
    m = build_cnn((28, 28, 1), 26)
    m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    m.fit(x_tr / 255.0, y_tr, validation_data=(x_te / 255.0, y_te), epochs=20, batch_size=256,
          callbacks=get_callbacks("models/az_cnn.keras"))


if __name__ == "__main__":
    train_mnist()
    train_shapes()
    if os.path.exists("data/A_Z Handwritten Data.csv"):
        train_az()
