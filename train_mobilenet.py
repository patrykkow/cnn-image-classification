"""
Trenowanie modelu MobileNetV2 do klasyfikacji obrazów ludzi i nie-ludzi.
"""

import utils as mk
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
import matplotlib.pyplot as plt


def modelUczacyMobilenet():
    """
       Trenuje model MobileNetV2 na obrazach ludzi i nie-ludzi i zapisuje go do pliku.

       Dane są ładowane z folderu z podziałem na klasy, poddawane augmentacji, a następnie
       wykorzystywane do trenowania modelu transfer learningowego. Wyniki treningu są wizualizowane.
       """
    mk.make()
    # Parametry
    dataset_dir = 'human-and-non-human\\training_set\\training_set'
    img_height, img_width = 224, 224  # MobileNetV2 wymaga min. 96x96, zalecane 224x224
    batch_size = 32
    epochs = 10

    # Przygotowanie danych z augmentacją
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
        classes=['non-humans', 'humans']
    )

    validation_generator = train_datagen.flow_from_directory(
        dataset_dir,
        target_size=(img_height, img_width),
        batch_size=batch_size,
        class_mode='binary',
        subset='validation',
        shuffle=False,
        classes=['non-humans', 'humans']
    )

    # Wczytanie MobileNetV2 bez górnej warstwy
    base_model = MobileNetV2(input_shape=(img_height, img_width, 3),
                             include_top=False,
                             weights='imagenet')
    base_model.trainable = False  # zamrożenie wag

    # Dodanie własnych warstw
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=base_model.input, outputs=predictions)

    # Kompilacja modelu
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.summary()

    # Trening
    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=validation_generator
    )

    # Zapis modelu
    model.save('models/mobilenet_model.h5')
    print("Model zapisano jako mobilenet_model.h5")

    # Wykresy
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(1, epochs+1)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Trenowanie')
    plt.plot(epochs_range, val_acc, label='Walidacja')
    plt.title('Dokładność')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Strata trening')
    plt.plot(epochs_range, val_loss, label='Strata walidacja')
    plt.title('Strata')
    plt.legend()

    plt.tight_layout()
    plt.show()