# Filtr antyspamowy: sieć neuronowa + system rozmyty

Prosty filtr spamu w Pythonie, który łączy dwa podejścia:

- **sieć neuronowa (MLP)** analizuje treść wiadomości i zwraca prawdopodobieństwo spamu,
- **system rozmyty (Mamdani)** łączy ten wynik z prostymi cechami wiadomości (udział wielkich liter, liczba linków) i oblicza końcową ocenę ryzyka w skali 0-100.

## Jak to działa

```
e-mail → TF-IDF → sieć neuronowa (MLP) → p_nn ──┐
       └→ cechy: wielkie litery, linki ─────────┤
                                                 ▼
                              system rozmyty → ryzyko 0-100 → OK / PODEJRZANY / SPAM
```

1. **TF-IDF** zamienia tekst maila na wektor liczb (waga słowa zależy od tego, jak często występuje w mailu i jak rzadkie jest w całym zbiorze).
2. **MLP** (`hidden_layer_sizes=(64, 32)`, ReLU, early stopping) zwraca prawdopodobieństwo spamu `p_nn` z zakresu 0-1.
3. **Cechy pomocnicze**: `caps` (udział wielkich liter wśród liter) oraz `links` (liczba linków, maksymalnie 5).
4. **System rozmyty** na podstawie trzech wejść (`p_nn`, `caps`, `links`) i zestawu reguł JEŻELI-TO oblicza zmienną `risk`. Defuzzyfikacja metodą środka ciężkości.
5. **Werdykt** na podstawie ryzyka:

| Ryzyko | Werdykt |
|---|---|
| poniżej 35 | OK |
| 35-65 | PODEJRZANY |
| powyżej 65 | SPAM |

## Struktura projektu

```
spam_filter/
├── spam.csv           # dane uczące (kolumny: text, label)
├── fuzzy_part.py      # cechy pomocnicze + system rozmyty
├── train.py           # trening sieci, zapis model.pkl
├── predict.py         # ocena pojedynczego maila
├── requirements.txt   # zależności
└── README.md
```

Plik `model.pkl` powstaje po uruchomieniu `training.py` i zawiera wyuczony słownik TF-IDF oraz wagi sieci. System rozmyty nie jest uczony, więc jest tworzony z kodu przy każdym uruchomieniu.

## Instalacja

Wymagany Python 3.9 lub nowszy.

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

Zawartość `requirements.txt`:

```
numpy
pandas
scikit-learn
scikit-fuzzy
joblib
packaging
```

W PyCharmie wystarczy otworzyć folder jako projekt, wybrać środowisko wirtualne (`.venv`) i uruchomić `pip install -r requirements.txt` w zakładce Terminal.

## Format danych

Plik `spam.csv` musi mieć dwie kolumny:

| Kolumna | Opis |
|---|---|
| `text` | treść wiadomości |
| `label` | `spam` lub `ham` (zwykła wiadomość) |

Dołączony plik jest zbiorem testowym wygenerowanym z szablonów (angielskim), więc służy tylko do sprawdzenia, czy program działa. Do realnych wyników użyj prawdziwego zbioru, np. *SMS Spam Collection* (UCI / Kaggle) lub *SpamAssassin*, zachowując te same nazwy kolumn.

## Użycie

### 1. Trening (jednorazowo)

```bash
python training.py
```

Wypisuje raport jakości sieci (precision, recall, F1) na zbiorze testowym i zapisuje `model.pkl`. Trening trzeba powtórzyć tylko wtedy, gdy zmienią się dane lub wersja biblioteki `scikit-learn`.

### 2. Sprawdzenie maila

```bash
# treść podana wprost
python predict.py --text "WIN FREE MONEY!!! Click http://scam.xyz now"

# plik .eml lub .txt
python predict.py --file mail.eml

# treść wklejona ręcznie (zakończ Ctrl+D, w Windows Ctrl+Z i Enter)
python predict.py
```

Przykładowy wynik:

```
Sieć neuronowa: 0.97
Ryzyko (rozmyte): 88.4 / 100
Werdykt: SPAM
```

Plik `.eml` można pobrać z poczty: w Gmailu menu "⋮" przy wiadomości, potem "Pobierz wiadomość".

## System rozmyty w skrócie

**Wejścia i zbiory rozmyte**

| Zmienna | Zbiory |
|---|---|
| `p_nn` (0-1) | low, medium, high |
| `caps` (0-1) | low, high |
| `links` (0-5) | few, many |

**Wyjście:** `risk` (0-100) ze zbiorami low, medium, high.

**Reguły** (Mamdani, AND = minimum):

1. `p_nn` high → ryzyko high
2. `p_nn` low i `links` few → ryzyko low
3. `p_nn` low i `caps` high → ryzyko medium
4. `p_nn` medium i `links` many → ryzyko high
5. `p_nn` medium i `caps` high → ryzyko high
6. `p_nn` medium, `caps` low i `links` few → ryzyko medium
7. `p_nn` low → ryzyko low (reguła ogólna)
8. `p_nn` medium → ryzyko medium (reguła ogólna)

Reguły 7 i 8 gwarantują, że dla każdego wejścia odpali się co najmniej jedna reguła (bez nich `compute()` może zgłosić błąd dla niektórych kombinacji wejść).

Sens systemu: sieci ufamy, gdy jest pewna, a cechy pomocnicze mają największy wpływ tam, gdzie sieć jest niepewna.

## Ograniczenia

- Model zna tylko słownictwo ze zbioru uczącego. Wytrenowany na danych z szablonów słabo poradzi sobie z prawdziwym spamem.
- Słownik i lista stop-słów są angielskie. Dla maili po polsku trzeba uczyć na polskich danych i usunąć `stop_words="english"` w `training.py`.
- Funkcje przynależności i reguły są dobrane ręcznie (wiedza ekspercka) i można je stroić.
- Cechy pomocnicze są proste. Nie analizują nadawcy, nagłówków ani załączników.

## Pomysły na rozbudowę

- więcej cech dla systemu rozmytego (liczba wykrzykników, słowa typu "pilne" / "urgent", długość wiadomości),
- wykresy funkcji przynależności (`zmienna.view()`) i porównanie metryk: sama sieć kontra sieć z systemem rozmytym,
- lematyzacja i obsługa języka polskiego (np. spaCy `pl_core_news_sm`),
- głębsza sieć w Keras / PyTorch (Embedding + LSTM),
- prosty interfejs graficzny (np. Streamlit).

## Technologie

Python, scikit-learn (TF-IDF, MLPClassifier), scikit-fuzzy, pandas, numpy, joblib.
