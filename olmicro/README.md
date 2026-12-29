# OPRD-Vanilla · Olmicro 810M

Pytanie badawcze brzmi, jak szybko surowe MSE na kontynuacjach ucznia zmniejsza lukę NLL wobec nauczyciela. Oba checkpointy [Ai2](https://huggingface.co/allenai/olmicro-810m-base) pochodzą z pierwszego etapu pretrainingu, kroki 4000 i 191000 (20,97 i 1001,39 mld tokenów). Rewizje są w pair.json.

Z głównego katalogu repo na riggu, po zwolnieniu GPU dla drugiej komendy

```bash
bash olmicro/run.sh prepare
bash olmicro/run.sh pilot
```

Przygotowanie pobiera około 3,3 GB plików, weryfikuje SHA-256, tokenizuje WikiText-2 raw i tworzy osobny venv nad PyTorchem rigga. Wymaga uv i curl. OL_ROOT domyślnie wskazuje /media/nvme_2tb/maked/olmicro_oprd. Dodatkowo potrzeba miejsca na biblioteki, cache kompilacji i około 3,3 GB na dwa eksporty. Launcher korzysta z 8 GPU, DDP, BF16 i FLA. Każda karta obsługuje 8 niezależnych prefiksów. Pierwsze uruchomienie kompiluje Triton.

Pilot uruchamia smoke (2 aktualizacje, kontrola cache i zmian wag, 16 okien ewaluacji), a po sukcesie train od oryginalnego studenta. Można je uruchomić oddzielnie. Argumenty pilota dotyczą pełnego treningu. W&B zapisuje przebieg w olmicro-oprd, można wyłączyć przez --no-wandb. Po ostatnim kroku train zapisuje model HF w runs/.../step_00100. Smoke nie tworzy checkpointów.

## Zapis rotacyjny

Domyślnie co 10 kroków przed końcem treningu powstaje eksport HF w `rolling/step_XXXXX`. Po ukończeniu zapisu rank 0 atomowo przełącza symlink `rolling/latest` i usuwa poprzedni eksport rotacyjny. Po 100 krokach pozostają `rolling/step_00090` i osobny `step_00100`. Parametr `--rolling-every 5` zmienia interwał, a `--rolling-every 0` zostawia tylko eksport końcowy. Eksport obejmuje wagi, konfigurację, kod i tokenizer. Nie ma uploadu ani stanu optymalizatora do dokładnego wznowienia treningu.

## Protokół pilota

- 100 kroków, batch globalny 64, AdamW z kopiami FP32, LR 1e-5, rozgrzewka 5 kroków, clip 1, brak weight decay. Parametry pilota są propozycją dla tej pary modeli.
- Losowe prefiksy 128 tokenów z WikiText-2 train. Uczeń co krok losuje 128 nowych tokenów z pełnego rozkładu przy T=1. Nauczyciel widzi dokładnie tę samą sekwencję.
- [Równanie 6](https://arxiv.org/html/2606.06021v4#S3.SS1). Surowe MSE wyjść wszystkich 15 bloków przed końcowym RMSNorm. Średnia po cechach, tokenach kontynuacji do pierwszego EOS włącznie, warstwach i przykładach. Zamrożony nauczyciel, końcowy norm i głowica ucznia. Bez adapterów, CE, KL i normalizacji reprezentacji.
- WikiText-2 test, pierwsze i ostatnie 64 pełne okna po 512 jak w sondzie Machiny. Każde okno daje 511 predykcji. Ocena startowa obu modeli i ucznia po krokach 1, 5, co 10 oraz na końcu. Ten test służy do monitorowania pilota. Do ostatecznej oceny po doborze hiperparametrów potrzebny będzie niezależny zbiór.
- W metrics.jsonl metryka gap_closed_pct = 100 × (NLL_start − NLL_teraz) / (NLL_start − NLL_teacher). Zero to start, 100 to wynik nauczyciela, wartości ujemne to regresja. Interpretować wraz z response_tokens, prompt_tokens i elapsed_seconds. Spadek oprd_mse może wynikać z samej zmiany skali.

## D32 i D33

D32 (Vanilla, W&B t672g27z) po 100 krokach i 805 779 nadzorowanych tokenach kontynuacji podniósł NLL z 3,22285 do 10,64726. Zamknięcie luki wyniosło −1884,32%. Przyczyna regresji pozostaje otwarta.

Po przygotowaniu danych można osobno porównać wagi początkowe z zapisanym modelem D32 i uruchomić D33 od oryginalnego studenta.

```bash
bash olmicro/run.sh probe /media/nvme_2tb/maked/olmicro_oprd/runs/vanilla-train-20261229-012235/step_00100
bash olmicro/run.sh d33
```

D33 wykonuje smoke i 100 kroków z identycznym harmonogramem i próbkowaniem prefiksów. Jedyna zmiana celu to podzielenie każdego wektora ucznia i nauczyciela przez jego własny RMS w FP32 (minimum 1e-6) przed obliczeniem MSE. Gradient przechodzi przez normalizację ucznia. Rollouty mogą się różnić wraz ze zmianami wag. Sam trening bez smoke uruchamia tryb `normalized`.

Podczas każdej ewaluacji na stałych oknach testowych mierzymy na wszystkich pozycjach RMS aktywacji, stosunek RMS ucznia do RMS nauczyciela, średni kosinus na token i surowe MSE. `geometry/radial_fraction` to suma kwadratów różnic długości wektorów podzielona przez sumę kwadratów odległości wektorów po tokenach i warstwach. Pozostałe wartości `geometry/*` są średnimi z warstw. Pomiary per warstwa trafiają do metrics.jsonl i w treningu także do W&B. Sonda zapisuje wyłącznie lokalny raport, nie modyfikuje wag.

## D34 · Zamiana końcowej normalizacji i głowicy

Po D33 uruchom `bash olmicro/run.sh d34`. Bez argumentu wybierany jest najnowszy zakończony krok 100 z przebiegów D33. Można wskazać katalog konkretnego eksportu jako dodatkowy argument. Sonda używa jednej karty (domyślnie GPU 0) i zapisuje lokalny raport `runs/d34-*/report.json`. Nie zmienia checkpointów.

Kolejne litery oznaczają źródło backbone'u wraz z embeddingami, końcowego RMSNorm i LM head. S to student początkowy, D to D33, T to nauczyciel. Skrypt sprawdza identyczność wag normy i głowicy D33 ze studentem. Porównuje SSS, DSS i TTT z NLL w logu treningu, o ile dany krok miał ewaluację. Wartości bezwzględne różnic powyżej 0,001 wymagają sprawdzenia.

- `teacher_readout_delta` = DTT − STT. Ujemny wynik oznacza, że po destylacji norma i głowica nauczyciela lepiej przewidują tokeny z reprezentacji ucznia.
- `student_readout_delta` = DSS − SSS. Pokazuje zmianę przy oryginalnym wyjściu ucznia.
- DST i DTS izolują zamianę samej głowicy i samej normy przy stałym D33.
- `best_d33_minus_start` porównuje najniższe NLL czterech wariantów D33 z SSS. Jest to wybór na tej samej próbce, więc wymaga potwierdzenia na niezależnych danych.

Ujemne DTT − STT nie gwarantuje przewagi nad SSS. Raport obejmuje również NLL dla każdego okna i podobieństwo kosinusowe odpowiadających sobie wierszy macierzy wag z pominięciem wektorów zerowych.
