"""
    Trenuje prostą konwolucyjną sieć neuronową (CNN) do klasyfikacji obrazów.

    Model uczy się na zbiorze zawierającym obrazy ludzi i nie-ludzi, z wykorzystaniem
    augmentacji danych i walidacji. Wyniki są wizualizowane, a wytrenowany model zapisywany.

    Returns:
        None: Model zostaje zapisany jako plik HDF5.
    """

import utils as mk
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing import image   # do wczytywania pojedynczych obrazów
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.models import load_model
import os


def modelUczacyCNNProsty():
    """
    Buduje, trenuje i zapisuje prostą sieć CNN do klasyfikacji obrazów ludzi i nie-ludzi.
    Zbiór danych powinien być w katalogu 'training_set'. Model zapisuje się jako plik .h5.
    """
    mk.make()
    # Ustawienie podstawowych parametrów
    dataset_dir = 'human-and-non-human\\training_set\\training_set'    # główny folder z podfolderami 'humans' i 'non_humans'
    img_height = 150           # wysokość obrazu wejściowego
    img_width = 150            # szerokość obrazu wejściowego
    batch_size = 32            # rozmiar batchu (liczba obrazów na partię)
    epochs = 10                # liczba epok treningowych

    # Przygotowanie generatorów danych z augmentacją dla trenowania i skalowaniem dla walidacji
    train_datagen = ImageDataGenerator(
        rescale=1.0/255.0,       # skalowanie pikseli do zakresu [0,1]
        rotation_range=20,       # losowy obrót obrazów o +/- 20 stopni
        zoom_range=0.2,          # losowe powiększenie obrazów
        horizontal_flip=True,    # losowe odbicie obrazów w poziomie
        validation_split=0.2     # wydzielenie 20% danych na walidację
    )
    # Dla zbioru walidacyjnego stosujemy tylko skalowanie (bez augmentacji)
    val_datagen = ImageDataGenerator(
        rescale=1.0/255.0,
        validation_split=0.2
    )

    # Utworzenie generatora danych treningowych
    train_generator = train_datagen.flow_from_directory(
        dataset_dir,
        target_size=(img_height, img_width),
        batch_size=batch_size,
        class_mode='binary',        # tryb binarny - etykiety 0/1
        classes=['non-humans', 'humans'],  # Ustalona kolejność klas: 0 = non_humans, 1 = humans
        subset='training',
        shuffle=True,
        seed=42
    )

    # Utworzenie generatora danych walidacyjnych
    validation_generator = val_datagen.flow_from_directory(
        dataset_dir,
        target_size=(img_height, img_width),
        batch_size=batch_size,
        class_mode='binary',
        classes=['non-humans', 'humans'],  # taka sama kolejność klas jak powyżej
        subset='validation',
        shuffle=False
    )

    # Zbudowanie konwolucyjnej sieci neuronowej (CNN)
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(img_height, img_width, 3)),  # warstwa konwolucyjna 32 filtrów 3x3
        MaxPooling2D(pool_size=(2, 2)),                                                # warstwa łączenia (pooling) 2x2
        Conv2D(64, (3, 3), activation='relu'),                                         # kolejna warstwa konwolucyjna 64 filtrów 3x3
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(128, (3, 3), activation='relu'),                                        # kolejna warstwa konwolucyjna 128 filtrów 3x3
        MaxPooling2D(pool_size=(2, 2)),
        Flatten(),                                                                     # spłaszczenie wyników konwolucji
        Dense(128, activation='relu'),                                                 # gęsta warstwa ukryta z 128 neuronami
        Dropout(0.5),                                                                  # dropout 50% dla redukcji przeuczenia
        Dense(1, activation='sigmoid')                                                 # warstwa wyjściowa (1 neuron) z aktywacją sigmoid (klasyfikacja binarna)
    ])

    # Kompilacja modelu
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])

    # Wyświetlenie podsumowania architektury sieci
    model.summary()

    # Trenowanie modelu na danych treningowych z walidacją na zbiorze walidacyjnym
    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=validation_generator
    )

    # Wizualizacja przebiegu trenowania - wykresy dokładności i straty
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(1, epochs+1)

    # Wykres dokładności
    plt.figure(figsize=(8, 4))
    plt.plot(epochs_range, acc, label='Dokładność trening')
    plt.plot(epochs_range, val_acc, label='Dokładność walidacja')
    plt.title('Dokładność trenowania i walidacji')
    plt.xlabel('Epoka')
    plt.ylabel('Dokładność')
    plt.legend()
    plt.show()

    # Wykres straty
    plt.figure(figsize=(8, 4))
    plt.plot(epochs_range, loss, label='Strata trening')
    plt.plot(epochs_range, val_loss, label='Strata walidacja')
    plt.title('Strata trenowania i walidacji')
    plt.xlabel('Epoka')
    plt.ylabel('Wartość straty')
    plt.legend()
    plt.show()

    # Zapis wytrenowanego modelu do pliku
    model.save('models/modelCNNprosty.h5')
    print("Model zapisano do pliku model.h5")
