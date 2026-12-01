"""
Narzędzia pomocnicze do obsługi projektu: tworzenie katalogów, pobieranie datasetów z Kaggle, rozpakowywanie oraz usuwanie archiwów.
"""
import json
import requests
import zipfile
import os
from requests.auth import HTTPBasicAuth


def archiveDel(plik_do_usuniecia = "dataset.zip"):
    """
        Usuwa powstały dataset.zip, jeśli istnieje.

        Args:
            plik_do_usuniecia (str): Ścieżka do pliku ZIP do usunięcia.
    """
    if os.path.isfile(plik_do_usuniecia):
        os.remove(plik_do_usuniecia)
    else:
        pass


def make():
    """
     Tworzy folder 'models', jeśli jeszcze nie istnieje.
     """
    folder_name = "models"
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)
    else:
        pass


def pobieranieDataSet(nazwaDataSet):
    """
    Pobiera i rozpakowuje dataset z Kaggle na podstawie identyfikatora datasetu.

    Używa poświadczeń z pliku 'kaggle.json'. Dane są pobierane w postaci pliku ZIP
    i rozpakowywane do bieżącego katalogu.

    Args:
        nazwaDataSet (str): Nazwa datasetu na Kaggle (np. 'user/dataset-name').
    """
    with open("kaggle.json") as f:
        creds = json.load(f)
    username = creds["username"]
    key = creds["key"]
    download_url = f"https://www.kaggle.com/api/v1/datasets/download/{nazwaDataSet}"
    zip_path = "dataset.zip"
    extract_to = "./"
    print("Pobieranie danych z Kaggle...")
    response = requests.get(download_url, auth=HTTPBasicAuth(username, key), stream=True)
    if response.status_code != 200:
        print("Błąd podczas pobierania danych:", response.status_code)
        print(response.text)
        exit(1)
    with open(zip_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
    print("Pobieranie zakończone:", zip_path)
    print("Rozpakowywanie danych...")
    os.makedirs(extract_to, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)

    print("Rozpakowano do folderu:", extract_to)
    archiveDel()
