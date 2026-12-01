"""Proste menu - Służy do odpalenia modułów w jednym miejscu"""

import utils as u
import CNN_prosty as cnnp
import CNN_zlozony as cnnz
import train_mobilenet as mobilenet
import mobilenet_cancer as cancer
import testowanie_modelu as tm


e = -1
while e != 0:
    print("""Wybierz opcje:
------ Konfiguracja ------
1.  Ściągnij i rozpakuj cały DataSet dla rozpoznawania twarzy.
2.  Ściągnij i rozpakuj cały DataSet dla rozpoznawania pieprzyków.
------ Trenowanie ------
3.  Rozpoznawanie twarzy sieć CNN Prosta (Model 1).
4.  Rozpoznawanie twarzy sieć CNN Złożona (Model 2).
5.  Rozpoznawanie twarzy sieć MobilenetV2 (Model 3).
6.  Rozpoznawanie pieprzyka sieć MobilenetV2 (Model 4).
------ Testowanie ------
7.  Model 1
8.  Model 2
9.  Model 3
10. Model 4
""")
    e = int(input("Podaj numer (0-10):"))
    if e == 1:
        u.pobieranieDataSet("aliasgartaksali/human-and-non-human")
    elif e == 2:
        u.pobieranieDataSet("hasnainjaved/melanoma-skin-cancer-dataset-of-10000-images")
    elif e == 3:
        cnnp.modelUczacyCNNProsty()
    elif e == 4:
        cnnz.modelUczacyCNNZlozony()
    elif e == 5:
        mobilenet.modelUczacyMobilenet()
    elif e == 6:
        cancer.modelUczacyMobilenetCancer()
    elif e == 7:
        tm.testowanie('modelCNNprosty')
    elif e == 8:
        tm.testowanie('modelCNNzlozony')
    elif e == 9:
        tm.testowanie('mobilenet_model', img_height=224, img_width=224)
    elif e == 10:
        tm.testowanie('skin_cancer_best_model',
                      truedir='melanoma_cancer_dataset/test/benign',
                      falsedir='melanoma_cancer_dataset/test/malignant',
                      label="Cancer",
                      img_height=224,
                      img_width=224)
    else:
        e = 0

