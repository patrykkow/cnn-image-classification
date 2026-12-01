"""
Moduł do testowania wytrenowanego modelu klasyfikującego obrazy (np. ludzi vs nie-ludzi).
Zawiera funkcje do predykcji na folderach, generowania podsumowania wyników
oraz wizualizacji skuteczności modelu.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image


# Funkcja do predykcji na folderze
def predict_on_folder(folder_path, img_width, img_height, model, true_label):
    """
    Przeprowadza predykcję na folderze zawierającym obrazy i liczy trafienia.

    Args:
        folder_path (str): Ścieżka do folderu z obrazami.
        img_width (int): Szerokość obrazu wejściowego.
        img_height (int): Wysokość obrazu wejściowego.
        model (Model): Wczytany model Keras.
        true_label (int): Oczekiwana etykieta (0 lub 1).

    Returns:
        tuple: (liczba trafień, liczba wszystkich obrazów)
    """
    correct = 0
    total = 0
    for fname in os.listdir(folder_path):
        if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue  # pomijaj inne pliki
        img_path = os.path.join(folder_path, fname)
        img = image.load_img(img_path, target_size=(img_height, img_width))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0

        prediction = model.predict(img_array, verbose=0)[0][0]
        predicted_label = 1 if prediction > 0.5 else 0

        if predicted_label == true_label:
            correct += 1
        total += 1

    return correct, total


def autolabel(bars, ax):
    """
    Dodaje etykiety liczby nad słupkami wykresu.

    Args:
        bars: Obiekty słupków (np. z plt.bar).
        ax: Obiekt osi matplotlib.
    """
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom')


def testowanie(model, truedir = 'human-and-non-human/test_set/test_set/humans',
               falsedir = 'human-and-non-human/test_set/test_set/non-humans',
               label = "Humans", img_height=150, img_width=150):
    """
    Wczytuje model i testuje jego skuteczność na zbiorze testowym.

    Oblicza trafienia dla dwóch klas i wizualizuje wyniki na wykresie słupkowym.

    Args:
        model (str): Nazwa pliku modelu bez rozszerzenia (.h5).
        truedir (str): Ścieżka do folderu z prawdziwymi przykładami pozytywnymi.
        falsedir (str): Ścieżka do folderu z przykładami negatywnymi.
        label (str): Nazwa klasy pozytywnej (do podpisów na wykresie).
        img_height (int): Wysokość obrazu.
        img_width (int): Szerokość obrazu.
    """
    print("Proszę czekać, trwa testowanie modelu... może potrwać kilka minut")
    # Wczytanie modelu
    model = load_model('models/' + model + '.h5')
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    # Aktywacja metryk przez jedno wywołanie evaluate (ucisza ostrzeżenie)
    dummy_input = np.zeros((1, img_height, img_width, 3))
    dummy_label = np.array([0])
    model.evaluate(dummy_input, dummy_label, verbose=0)

    # Predykcja na ludziach i nieludziach
    correct_human, total_human = predict_on_folder(truedir, img_width, img_height, model, true_label=1)
    correct_nonhuman, total_nonhuman = predict_on_folder(falsedir, img_width, img_height, model, true_label=0)

    # Podsumowanie
    print(f"[{label}] Trafienia: {correct_human} / {total_human}")
    print(f"[Non-{label}] Trafienia: {correct_nonhuman} / {total_nonhuman}")

    # Wykres
    labels = [label, 'Non-' + label]
    corrects = [correct_human, correct_nonhuman]
    wrongs = [total_human - correct_human, total_nonhuman - correct_nonhuman]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots()
    bar1 = ax.bar(x - width/2, corrects, width, label='Poprawne')
    bar2 = ax.bar(x + width/2, wrongs, width, label='Błędne')

    ax.set_ylabel('Liczba obrazów')
    ax.set_title('Wyniki klasyfikacji modelu')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    autolabel(bar1, ax)
    autolabel(bar2, ax)

    plt.tight_layout()
    plt.show()