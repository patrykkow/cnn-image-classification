"""
Moduł trenujący model MobileNetV2 do rozróżniania zmian skórnych: łagodnych i złośliwych.
Model korzysta z transfer learningu, danych z augmentacją i zapisuje najlepszy wynik.
"""

import os
import numpy as np
import utils as mk
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam


def modelUczacyMobilenetCancer():
    """
    Trenuje model MobileNetV2 do klasyfikacji zmian skórnych (benign vs malignant).
    Dane trenowane są z augmentacją, a model zapisuje się do pliku .h5.
    """
    mk.make()
    # Parametry
    dataset_dir = 'melanoma_cancer_dataset\\train'  # folder zawierający katalogi z danymi trenigpwymi'
    img_height, img_width = 224, 224  # 224 zalecany rozmiar dla MobileNetV2
    batch_size = 16
    epochs = 10

    # Augmentacja danych + podział na zbiór walidacyjny
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.2
    )

    train_generator = train_datagen.flow_from_directory(
        dataset_dir,
        target_size=(img_height, img_width),
        batch_size=batch_size,
        class_mode='binary',
        subset='training',
        shuffle=True,
        classes=['benign', 'malignant']
    )

    validation_generator = train_datagen.flow_from_directory(
        dataset_dir,
        target_size=(img_height, img_width),
        batch_size=batch_size,
        class_mode='binary',
        subset='validation',
        shuffle=False,
        classes=['benign', 'malignant']
    )

    # Wczytanie bazowego modelu MobileNetV2 (bez ostatnich warstw)
    base_model = MobileNetV2(input_shape=(img_height, img_width, 3),
                             include_top=False,
                             weights='imagenet')
    base_model.trainable = False  # zamrożenie wag

    # Dodanie własnych warstw klasyfikujących
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    output = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=base_model.input, outputs=output)

    # Kompilacja modelu
    model.compile(optimizer=Adam(learning_rate=0.0001),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])

    model.summary()

    # Callbacks
    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True),
        ModelCheckpoint('skin_cancer_best_model.h5', save_best_only=True)
    ]

    # Trenowanie modelu
    history = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=epochs,
        callbacks=callbacks
    )

    # Wizualizacja wyników treningu
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    epochs_range = range(1, len(acc) + 1)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Trening')
    plt.plot(epochs_range, val_acc, label='Walidacja')
    plt.title('Dokładność')
    plt.xlabel('Epoka')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Strata trening')
    plt.plot(epochs_range, val_loss, label='Strata walidacja')
    plt.title('Strata')
    plt.xlabel('Epoka')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.show()

    # Zapis ostatecznego modelu
    model.save('models/skin_cancer_best_model.h5')
    print("Model zapisano jako skin_cancer_best_model.h5")