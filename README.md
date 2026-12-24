# OPRD-Link v0.1

Pierwszy prototyp do [projektu badania](WIP_OPRD_Link.md). Kalibracja i trening wykorzystują wspólne ID tokenów. Testy CPU obejmują małe modele. Uruchomienie na docelowych 8 GPU wymaga sprawdzenia na riggu.

## Start na riggu

Skrypty używają modeli Run15 i Instruktora 7B 2, danych oraz środowiska z /media/nvme_2tb/maked/poziomka_oprd_bridge i SGLang z ~/projects/sglang. Wymagają zaufanego kodu obu modeli, Pythona 3.11, Transformers 4.57.3, PyTorch z FSDP2 i grouped_mm, NumPy, safetensors, accelerate i opcjonalnie W&B. Zachowują NCCL_SHM_DISABLE=1, NCCL_P2P_LEVEL=SYS, NCCL_CUMEM_ENABLE=0 i wspólne NCCL. Nie trzeba ładować env.sh Bridge.

~~~bash
cd /media/nvme_2tb/maked
git clone https://github.com/adamo1139/OPRD-Link.git poziomka_link/repo
cd poziomka_link/repo
bash smoke_rig.sh
~~~

Smoke kalibruje mały adapter na 64 rozmowach, po czym wykonuje trzy aktualizacje przy globalnym batchu 256, do 32 sekwencji na mikrobatch, ewaluacji na 8 promptach i jednym końcowym zapisie. Wymaga miejsca na eksport ok. 8,3 GB, adapter i logi. W&B można wyłączyć przez WANDB_MODE=disabled. Wyniki trafiają do osobnego katalogu smoke z datą. Smoke sprawdza mechanikę, jego adapter ma zbyt małą próbkę do oceny jakości.

## Pełna kalibracja

~~~bash
bash run_rig.sh fit --count 4096 --positions 64 --dim 256 --channel 8
~~~

GPU 0 generuje odpowiedzi, GPU 1 liczy nauczyciela, GPU 2 ucznia, GPU 3 wykonuje rozkłady i obliczenia dla par. Domyślne ścieżki można nadpisać zmiennymi LINK_ASSETS, LINK_ROOT, LINK_STUDENT, LINK_TEACHER, LINK_TRAIN_PROMPTS, LINK_EVAL_PROMPTS, LINK_PY i SGLANG_PY. LINK_FIT_OUT wskazuje katalog adaptera. Użyj nowego katalogu dla każdej próby. Przebieg nie wznawia się automatycznie.

W katalogu adaptera powstają lokalne pliki sequences.jsonl (tokeny i wybrane pozycje), manifest.json (ustawienia i skróty plików modeli), report.json (źródła, routing, wariancja PCA, kosinus fit i walidacji, kontrola z przesunięciem, plany) i link.pt. Właściwe dopasowanie wykorzystuje 80% rozmów, pozostałe służą do wyznaczenia kosztów. Domyślny podział rozmów jest deterministyczny, generacja SGLang może się różnić.

Dla stanów oraz przyrostów osobno wyznaczamy PCA i ortogonalne dopasowanie każdej pary. Z macierzy wag odczytujących i zapisujących strumień oraz momentów krzyżowych projekcji ze stanami, przyrostami, wyjściami attention, MLP i dostępnymi bramkami Bailing budujemy macierze zależności. Cztery zachłanne podziały grupują kierunki podobne, różne, równoważą energię oraz ograniczają poprzednie powtórzenia. Te same permutacje działają po obu stronach w dopasowanej przestrzeni. Wagi modeli nie zmieniają kolejności.

Pierwsza heurystyka kosztu OT to C = 1 − c − w max(0, c − b − σ) max(0, 1 − c). c oznacza kosinus walidacyjny, b kontrolę z cyklicznym przesunięciem tokenów w partii, σ odchylenie średnich kosinusów partii ważone liczbą tokenów. Domyślnie --gap-weight 1, kontrola --gap-weight 0. Luka nie jest pomiarem przewagi merytorycznej. Sinkhorn z --epsilon 0.05 zachowuje pełne plany. Nie ma ponownej kalibracji w treningu.

## Trening ucznia

Po sprawdzeniu raportu uruchom krótki test docelowego adaptera. Dla niestandardowego katalogu ustaw LINK_ADAPTER na ścieżkę do link.pt.

~~~bash
bash run_rig.sh train --steps 3 --global-batch-size 256 --micro-sequences 32 \
  --eval-n 8 --eval-every 3 --rolling-save-every 0 --save-every 3 \
  --wandb-project poziomka-oprd-link
~~~

Launcher ustawia `SG_CONCURRENCY=128` dla limitu żądań SGLanga i maksymalnego batcha CUDA Graphs. W fazie `train` nauczyciel dostaje `TEACHER_BATCH_TOKENS=16384` tokenów z paddingiem, do 32 sekwencji na forward. Przy braku VRAM na GPU 1 można ustawić `TEACHER_BATCH_TOKENS=8192`. Kalibracja ma oddzielne `--batch-tokens`.

Świeże odpowiedzi generuje SGLang na GPU 0. Nauczyciel na GPU 1 przekazuje przez loopback każdej randze tylko jej cele BF16 i logproby. GPU 2–7 trenują FSDP2, a synchronizacja wag odbywa się przez NCCL. Router Poziomki, głowica, końcowa normalizacja oraz adapter pozostają zamrożone. Eksport HF zawiera BF16 i routery FP32 bez optymalizatora. Monitoruj wolne miejsce, domyślnie rolling co 15 kroków oraz eksport co 90 i na końcu. LINK_OUT ustawia nowy katalog treningu.

Strata jest średnią po tokenach odpowiedzi. Każdy sygnał łączy globalny i lokalny dystans kosinusowy oraz karę za różnicę logarytmów norm (--norm-weight 0.1). --delta-weight 0.5 ustala udział przyrostów. --edge-chunk 4 ogranicza liczbę połączeń jednocześnie w autograd. W razie OOM spróbuj 1 i zmniejsz --micro-tokens. Raportowane eval to estymatory KL oraz długości, Łodyga działa osobno.

## Testy

~~~bash
OMP_NUM_THREADS=2 python -m unittest discover -v
OMP_NUM_THREADS=2 python check_moe.py /ścieżka/do/lokalnego/modelu/Run15
~~~

Drugi test używa kodu Poziomki z losowymi małymi wagami. Obsługa dotyczy dekoderów w układzie Llama i BailingMoeV2 z osobną głowicą, wymaga też obsługi ucznia przez SGLang. Procedury R&D ze szkicu dotyczące zweryfikowanych referencji, diagnostyki spójności map i próbkowania rzadkich ekspertów pozostają do sprawdzenia.

Infrastruktura uruchamiania, komunikacji, eksportu, testy i część pętli treningowej pochodzą z adamo1139/poziomka-destylacja (df27da4, oprd_bridge) i adamo1139/simopd (daa9c22). Zobacz LICENSE.runtime.
