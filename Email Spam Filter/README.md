# Filtr antyspamowy: sieć neuronowa + system rozmyty

Prosty filtr spamu w Pythonie, który łączy dwa podejścia:

- **sieć neuronowa (MLP)** analizuje treść wiadomości i zwraca prawdopodobieństwo spamu,
- **system rozmyty (Mamdani)** łączy ten wynik z prostymi cechami wiadomości (udział wielkich liter, liczba linków) i oblicza końcową ocenę ryzyka w skali 0-100.

## Jak to działa

```
e-mail (.txt) → TF-IDF → sieć neuronowa (MLP) → p_nn ──┐
              └→ cechy: wielkie litery, linki ─────────┤
                                                       ▼
                                    system rozmyty → ryzyko 0-100 → NOT SPAM / SUSPICIOUS / SPAM
```

1. **TF-IDF** zamienia tekst maila na wektor liczb (maksymalnie 5000 cech, z pominięciem angielskich stop-słów i zamianą na małe litery).
2. **MLP** (`hidden_layer_sizes=(64, 32)`, aktywacja ReLU, `early_stopping=True`) zwraca prawdopodobieństwo spamu `p_nn` z zakresu 0-1.
3. **Cechy pomocnicze** (zdefiniowane w `fuzzy_network.py`): `caps_ratio` (udział wielkich liter wśród wszystkich liter) oraz `link_count` (liczba linków `http://`, `https://` lub `www.`, ograniczona do maksymalnie 5).
4. **System rozmyty** na podstawie wejść oraz zestawu reguł JEŻELI-TO oblicza zmienną `risk` w skali 0-100.
5. **Werdykt** na podstawie wyliczonego ryzyka:

| Ryzyko | Werdykt |
|---|---|
| poniżej 35 | `NOT SPAM` |
| 35–65 | `SUSPICIOUS` |
| powyżej 65 | `SPAM` |

## Struktura projektu

```
spam_filter/
├── spam.csv                      # dane uczące (kolumny: text, label)
├── fuzzy_network.py              # ekstrakcja cech pomocniczych + system rozmyty
├── training.py                   # trening sieci MLP i zapis wytrenowanego modelu
├── predict.py                    # klasyfikacja pojedynczej wiadomości z pliku .txt
├── model_email_spam_filter.pkl   # wygenerowany plik z wektoryzatorem TF-IDF i wagami sieci
└── README.md                     # dokumentacja projektu
```

Plik `model_email_spam_filter.pkl` powstaje automatycznie po uruchomieniu `training.py`. System rozmyty nie wymaga uczenia – jest budowany bezpośrednio z kodu przy każdym uruchomieniu predykcji.

## Instalacja

Wymagany Python 3.9 lub nowszy.

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows
.venv\Scripts\activate

pip install numpy pandas scikit-learn scikit-fuzzy joblib
```

## Format danych

Plik `spam.csv` musi zawierać dwie kolumny:

| Kolumna | Opis |
|---|---|
| `text` | treść wiadomości |
| `label` | `spam` lub `ham` (zwykła wiadomość) |

## Użycie

### 1. Trening modelu (jednorazowo)

```bash
python training.py
```

Skrypt dzieli dane w proporcji 80/20 (ze stratyfikacją), trenuje sieć neuronową, wyświetla raport klasyfikacji (`precision`, `recall`, `f1-score`) na zbiorze testowym i zapisuje wektoryzator oraz model do pliku `model_email_spam_filter.pkl`.

### 2. Sprawdzenie wiadomości

Skrypt `predict.py` przyjmuje jako argument pozycyjny ścieżkę do niepustego pliku tekstowego z rozszerzeniem `.txt`:

```bash
python predict.py wiadomosc.txt
```

Przykładowy wynik działania programu:

```text
Neural Network: 0.97
Risk: 83.3 / 100
Verdict: SPAM
```

## System rozmyty

System zaimplementowany w `fuzzy_network.py` opiera się na bibliotece `scikit-fuzzy`:

**Zmienne wejściowe i wyjściowe**

| Zmienna | Zakres | Zbiory rozmyte |
|---|---|---|
| `p_nn` (wejście) | 0–1 | `low`, `medium`, `high` |
| `caps` (wejście)* | 0–1 | `low`, `high` |
| `links` (wejście)* | 0–5 | `few`, `many` |
| `risk` (wyjście) | 0–100 | `low`, `medium`, `high` |

**Aktywne reguły wnioskowania:**

1. Jeżeli `p_nn` jest `high` $\rightarrow$ `risk` jest `high`
2. Jeżeli `p_nn` jest `low` $\rightarrow$ `risk` jest `low`
3. Jeżeli `p_nn` jest `medium` $\rightarrow$ `risk` jest `medium`

**Reguły przygotowane do aktywacji (obecnie zakomentowane):**

- `p_nn` `low` i `links` `few` $\rightarrow$ `risk` `low`
- `p_nn` `low` i `caps` `high` $\rightarrow$ `risk` `medium`
- `p_nn` `medium` i `links` `many` $\rightarrow$ `risk` `high`
- `p_nn` `medium` i `caps` `high` $\rightarrow$ `risk` `high`
- `p_nn` `medium`, `caps` `low` i `links` `few` $\rightarrow$ `risk` `medium`

## Ograniczenia i kierunki rozwoju

- **Język danych:** Wektoryzator TF-IDF jest skonfigurowany pod język angielski (`stop_words="english"`). Do obsługi polskich wiadomości należy użyć polskiego zbioru danych i usunąć ten parametr w `training.py`.
- **Aktywacja pełnego systemu rozmytego:** Odkomentowanie zmiennych `caps` i `links` w `fuzzy_network.py` oraz przekazanie ich w funkcji `fuzzy_risk()` pozwoli wykorzystać cechy ignorowane przez TF-IDF (wielkość liter i liczbę linków).
- **Obsługa formatów:** Rozszerzenie `predict.py` o obsługę plików `.eml` oraz podawanie tekstu bezpośrednio z linii poleceń.

## Technologie

Python, `scikit-learn` (TF-IDF, MLPClassifier), `scikit-fuzzy`, `pandas`, `numpy`, `joblib`.