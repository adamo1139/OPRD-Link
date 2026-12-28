# OPRD-Link v0.1

[Olmicro 810M — OPRD-Vanilla na riggu](olmicro/README.md)

[Dziennik eksperymentów i wyniki](EXPERIMENTS.md)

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

## PP6 z harmonogramem 1F1B

GPU 0 obsługuje SGLang, GPU 1 liczy logproby nauczyciela. GPU 2–7 mają kolejne grupy 3, 3, 3, 3, 2 i 2 bloków Poziomki Run15. Pierwszy etap zawiera embedding, ostatni końcową normalizację i głowicę. Każdy etap przechowuje swoje wagi BF16, kopię FP32 dla AdamW i akumuluje gradienty w FP32. Globalne przycinanie gradientu obejmuje wszystkie etapy. Każdy mikrobatch przechodzi przez wszystkie sześć etapów. W obrębie kroku generacja i scoring poprzedzają 1F1B. Po kroku wagi trafiają przez rangę 0 do SGLanga bez zapisu na dysk.

Pełny PowerOPD z Link-50 na riggu uruchamia `bash poweropd_pp6.sh`. Domyślnie zaczyna od step_00050 z 24 grudnia, z nowym AdamW, tworzy nowy katalog, 90 kroków i 32 mikrobatche po 8 sekwencji przy GBS 256. Ścieżki można ustawić przez LINK_STUDENT i LINK_OUT. Przed pierwszym długim przebiegiem można sprawdzić cały cykl łącznie z drugim krokiem i eksportem.

~~~bash
bash poweropd_pp6.sh --steps 2 --eval-n 8 --rolling-save-every 0
~~~

W ogólnym launcherze wybierz LINK_PARALLEL=pp6 i LINK_OBJECTIVE:

- `poweropd` wykorzystuje wyłącznie logproby z bieżących odpowiedzi ucznia. Nagroda tokenu to p_teacher^α − p_rollout^α z odłączonym gradientem. Domyślne α wynosi 10.
- `link` zachowuje zamrożoną głowicę i final norm. Wymaga oryginalnego ucznia zgodnego z adapterem.
- `link-poweropd` dodaje do Linka stratę PowerOPD pomnożoną przez `--power-weight` (domyślnie 1). Każdy etap dodaje gradient lokalnych strat reprezentacji do gradientu otrzymanego z kolejnego etapu. Głowica i final norm są trenowalne w obu wariantach z PowerOPD. Routery pozostają zamrożone.

~~~bash
LINK_PARALLEL=pp6 LINK_OBJECTIVE=link-poweropd bash run_rig.sh train \
  --steps 3 --global-batch-size 256 --micro-sequences 8 --micro-tokens 16384 \
  --power-alpha 10 --power-weight 1 --eval-n 8 --rolling-save-every 0
~~~

Metryka `padding_ratio` podaje udział paddingu we wszystkich pozycjach mikrobatchy. Przy OOM na etapach PP zmniejsz `--micro-sequences` do 4. Domyślny tryb `run_rig.sh train` bez zmiennych pozostaje FSDP2 z Linkiem. Test referencyjny na CPU uruchamia `OMP_NUM_THREADS=1 python -m unittest test_pipeline`. Opcjonalne TEST_BAILING wskazuje lokalny katalog z zaufanym kodem Poziomki do testu na małym losowym MoE.

### Joint Link + top-16 OPD (PP6)

Set `LINK_PARALLEL=pp6 LINK_OBJECTIVE=link-top16` for `bash run_rig.sh train`.
Start from the student used to calibrate the adapter. Every update minimizes
Link + `--top16-weight` (default 1) times reverse KL on the rollout student's
16 candidates, following [LastOPD, Eq. 1](https://arxiv.org/pdf/2609.28845#page=4).
Both distributions are renormalized on those IDs at the same prefix. The
teacher scores these candidates in its Link forward pass. The last stage
recomputes student logits with gradients, including the LM head and final
norm from step one. Routers stay frozen. Both losses use the global response
token count. W&B logs unweighted `train/top16_kl` and `train/link_loss`;
sampled KL metrics still use full-vocabulary log probabilities.

## OPRD-Link v0.2 (experimental PP6)

Use the original student and teacher from D7. The launcher checks the
shared vocabulary and both processes check checkpoint identities. Use
D7 components.pt directly. No fit stage is needed for this pair.

```bash
LINK_PARALLEL=pp6 LINK_OBJECTIVE=link-v2 LINK_ADAPTER="$DIAG7/components.pt" \
TEACHER_BATCH_TOKENS=4096 bash run_rig.sh train \
  --steps 3 --global-batch-size 64 --samples 1 --micro-sequences 4 \
  --lr 1e-5 --lr-schedule constant --warmup-steps 5 \
  --hidden-weight 8 --attention-weight 6 --ffn-weight 25 --top16-weight 1 \
  --embedding-weight 50 --head-weight 50 --relation-anchors 1024 --relation-active 2048 \
  --eval-n 8 --eval-every 3 --no-checkpoints
```

All three smoke steps fall within warmup. Global hidden and attention
use frozen D7 transports. The local FFN replays each tokenwise module on
detached response inputs. Only the local term stops at its input. Delta is
disabled. All blocks have the same coefficients. Top16 uses rollout support.
Routers remain frozen. Each step samples fresh shared non-special anchors
and up to 2048 additional distinct input or Top16 IDs per endpoint. The
teacher returns cosine similarities between the combined set and anchors.
Off-diagonal MSE contributes once per optimizer step per table. This adds
two small requests and no PCA or OT fitting. The decoder loss is averaged
over response tokens. Weighted endpoint losses are added separately.
W&B shows weighted loss terms, raw relation errors and overall gradient norm.
Router histograms include replay and checkpoint recomputation.

### Paired calibration without PCA

Run `python -u fit_paired.py --adapter "$LINK_ROOT/adapter" --out "$LINK_ROOT/paired-256"`
on the rig with the original manifest and sequences. Use a new output directory.
Set `LINK_ADAPTER="$LINK_ROOT/paired-256/components.pt"` for the v0.2 launcher.
No new generation is needed during calibration.

For each hidden, attention and FFN layer, accumulate the centered cross moment of
its outputs against the other model's mean output across depth at the same token.
The leading left singular vectors (randomized SVD, 32 extra directions, two
power iterations) define that layer's basis. The depth average gives all layers
equal weight, so opposite directions can cancel. Width remains 256 for the
original run. Each pair then gets its own Procrustes rotation and channel
permutations. Transport uses the original held-out split. The report records
null PCA variance fractions. Compare downstream quality separately because
cosines in different bases measure different projections.

### Archiving the original v0.2 run

On rigga, `python publish_v02.py --publish --cleanup` publishes step 100,
checks the public HF revision and deletes matching final weights plus completed
intermediate weights at steps 25, 50 and 75 in that run only. Intermediate
weights are discarded without upload. Logs and the HF receipt remain.
`python publish_v02.py --restore` restores the final weights from that revision.
