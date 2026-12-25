# Poziomka · dziennik eksperymentów 23–25 grudnia 2026

Źródła to logi z rigga, raporty Łodygi i konsola sond. Kropka oznacza separator dziesiętny. Podane średnie i SD pochodzą z raportów, a liczby są zaokrąglone. Brakujące dane oznaczono kreską. Jedna seria Łodygi obejmuje trzy ewaluacje tych samych wag.

## Modele i przebiegi

[Run15](https://huggingface.co/cpral/poziomka_instruct_eksperyment_bieg15_5214) to Poziomka MoE 4.12B, około 1.15B aktywnych parametrów, 16 bloków, krok 5214. [Instruktor Lotnictwa 7B 2](https://huggingface.co/cpral/instruktor-lotnictwa-7B-2-hf) ma 40 bloków dense. Szacunki pretreningu użytkownika wynoszą odpowiednio 90 i 8000 mld tokenów.

| Skrót | Start | Cel | Kroki | Odpowiedzi | W&B |
|---|---|---|---:|---:|---|
| B250 | Run15 | OPRD-Bridge r=8, 15 par | 250 | 64000 | ypqeduqj |
| BP90 | B250 | PowerOPD α=10 | 90 | 23040 | zf3b7tjg |
| L50 | Run15 | OPRD-Link 256D | 50 | 12800 | 2ojuqh80 |
| LP90 | L50 | PowerOPD α=10, PP6, świeży optimizer | 90 | 23040 | — |
| LT370 | Run15 | Link + Top-16 OPD 1:1, PP6 | 370 | 94720 | qu4tbtlm |

Global batch 256, jedna odpowiedź na prompt, limit odpowiedzi 256 tokenów i całej sekwencji 2048. Po filtracji 15966 promptów treningowych i 199 ewaluacyjnych. AdamW, LR 1e-5 po rozgrzewce, bez decay LR, zamrożone routery. L50 miał trenowane embeddingi wejściowe, zamrożone final RMSNorm i LM head, 1837002 tokeny odpowiedzi. LT370 miał trenowane final RMSNorm i LM head. Top-16 wybierano z rozkładu ucznia i renormalizowano obie strony. Zapis wag BF16, routery FP32.

### Lokalizacja

Podstawą ścieżek na rigga jest `/media/nvme_2tb/maked/`. B oznacza katalog `poziomka_oprd_bridge`, L oznacza `poziomka_link`. Nazwa katalogu Run15 kończy się kropką. Lista obejmuje również ścieżki historyczne.

| Obiekt | Ścieżka |
|---|---|
| Run15 | `B/models/poziomka_instruct_eksperyment_bieg15_5214.` |
| Teacher | `B/models/instruktor-lotnictwa-7B-2-hf` |
| B250 | `B/runs/train250-20261224-010955/step_00250` |
| BP90 | `B/runs/poweropd-a10-90steps-20261224-124741/step_00090` |
| Adapter | `L/adapter/link.pt` |
| L50 | `L/runs/link-256d-50steps-20261224-190203/step_00050` |
| LP90 | `L/runs/link50-poweropd-a10-pp6-20261224-224427/step_00090` |
| LT370 | `L/runs/link-top16-370steps-20261225-014638/step_00370` |

**Zachować lokalny LT370 do dalszej diagnostyki.** Skrypt publikacji to `publish_top16.py`. Repozytoria docelowe na HF są podane w skryptach publikacji. Potwierdzeniem uploadu jest lokalny `hf_verified.json`.

## Kalibracja

Bridge miał walidacyjny cosine 0.920 przy r=8 oraz 0.842 przy r=256 według [WIP](WIP_OPRD_Link.md). Link miał 197047 pozycji fit, 49667 walidacyjnych, overlap planów 0.8234, 4 permutacje i kanały po 8 wymiarów. SHA-256 adaptera L50 wynosi `9652dc889512f097b6c2adf88fc82113bc7727b858ca6677ecd7d53d6bbc4965`.

| Sygnał | PCA uczeń | PCA nauczyciel | Ważony cos | Efektywne połączenia | Fit cos śr. | Val cos min/śr./max | Shifted śr. | Batch SD śr. | Gap śr. |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| hidden | .5959 | .5113 | .67745 | 28.97 | .6240 | .3306/.6242/.7724 | .0173 | .0198 | .2102 |
| delta | .6117 | .4320 | .40442 | 25.59 | .3576 | .2073/.3546/.6730 | .0135 | .0224 | .2007 |

Pełne macierze planów są w `L/adapter/report.json`. Pozostałe pliki to `sequences.jsonl` i `manifest.json`.

## Trening i ewaluacja na generacjach ucznia

| Koniec treningu | Loss | Top16 KL | Grad norm | Tokeny w kroku | K1 train | K3 train | Rollout z nauczycielem / trening / sync [s] | VRAM allocated / reserved [GiB] |
|---|---:|---:|---:|---:|---:|---:|---|---|
| B250 | .01207 | — | .01654 | 36961 | .8512 | .8538 | 62.4 / 88.0 / 8.6 | 17.62 / 19.47 |
| BP90 | .01271 surrogate | — | .06659 | 39923 | .5364 | .5416 | 46.3 / 82.4 / 8.6 | 16.71 / 19.09 |
| L50 | .88195 | — | .05591 | 35142 | 1.0220 | 1.0034 | 52.7 / 84.7 / 8.4 | 17.69 / 20.01 |
| LT370 | 1.43013 | .47905 | .52305 | 40933 | .5070 | .4892 | 39.5 / 55.0 / 5.3 | 16.26 / 17.54 |

B250 końcowy cosine .95171. BP90 miał końcowe NLL ucznia .50273 i nauczyciela 1.03878. LT370 odpowiednio .46659 i .97326. Ostatnie kroki z tabeli miały 0 ponowień alokacji.

| Metryka | L50 kroki 1–5 | L50 kroki 46–50 | LT370 krok 370 |
|---|---:|---:|---:|
| Link loss | 1.01428 | .88966 | .95108 |
| Hidden global | .32736 | .27103 | .29595 |
| Hidden channel | .40822 | .35728 | .38087 |
| Hidden norm | .09107 | .08184 | .07718 |
| Delta global | .59772 | .52399 | .56444 |
| Delta channel | .66389 | .60170 | .63535 |
| Delta norm | .22257 | .17136 | .17852 |

| Eval | K1 | K3 | KL/odp. | Długość | Limit [%] |
|---|---:|---:|---:|---:|---:|
| B250 | .8297 | .8394 | 113.03 | 136.22 | 29.15 |
| BP90 | .5407 | .5771 | 78.48 | 145.15 | 29.65 |
| L50 krok 0 | .6580 | .6514 | 95.80 | 145.6 | 29.1 |
| 10 | .6682 | .6518 | 93.13 | 139.4 | 29.6 |
| 20 | .7493 | .7478 | 105.32 | 140.6 | 31.7 |
| 30 | .8663 | .8488 | 117.11 | 135.2 | 29.1 |
| 40 | .9506 | .9081 | 124.57 | 131.0 | 25.1 |
| 50 | 1.0497 | 1.0352 | 141.19 | 134.5 | 25.1 |
| LT370 | .5147 | .4943 | 73.74 | 143.27 | 28.64 |

## Łodyga / MT-Bench PL

[Łodyga](https://github.com/adamo1139/lodyga), 80 rozmów dwuturowych. Klasyczny sampler Poziomki, temperatura 0.6, top_p 0.9, min_p 0.05, frequency_penalty 0.15, max_tokens 7800, stop `<|im_end|>`, enable_thinking false, concurrency 80. W wariantach LT370 zmieniono tylko temperaturę. Wszystkie wiersze mają zero pustych tur. LT370 T=0.9 przebieg 3 oceniono ponownie tym samym sędzią po błędzie oceniania.

| Model | Wynik | Przebiegi lub zakres | SD | T1 | T2 | PL % | Piśm. | Role | Wnios. | Mat. | Kod | Ekstr. | Ścisłe | Human. |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Run15 | 2.25 | 2.16–2.31 | — | 2.46 | 2.03 | 94 | 3.12 | 3.52 | 2.05 | 1.72 | .95 | .93 | 2.50 | 3.20 |
| B250 | 1.56 | 1.55, 1.60, 1.52 | .04 | 1.75 | 1.36 | 97 | 2.40 | 2.67 | 1.23 | .71 | .97 | 1.13 | 1.27 | 2.05 |
| BP90 | 2.26 | 2.18, 2.32, 2.29 | .08 | 2.56 | 1.96 | 97 | 3.33 | 4.33 | 1.65 | 1.43 | .42 | 1.17 | 2.56 | 3.22 |
| L50 | 1.07 | .96, 1.10, 1.16 | .11 | 1.31 | .84 | 98 | 2.07 | 1.97 | .98 | .28 | .15 | .73 | .82 | 1.55 |
| LP90 | 2.12 | 1.89, 2.18, 2.28 | .21 | 2.55 | 1.69 | 97 | 3.12 | 3.82 | 1.72 | 1.16 | .52 | 1.03 | 2.34 | 3.23 |
| LT370 | 2.13 | 2.04, 2.11, 2.23 | .10 | 2.45 | 1.80 | 97 | 3.03 | 3.90 | 1.83 | .81 | .43 | .87 | 2.55 | 3.53 |
| LT370 T=.76 | 2.00 | 1.94–2.11 | — | 2.23 | 1.77 | 96 | 2.92 | 3.50 | 1.48 | 1.17 | .58 | .97 | 2.37 | 2.97 |
| LT370 T=.90 | 1.97 | 1.78–2.17 | — | 2.27 | 1.67 | 94 | 3.10 | 3.72 | 1.07 | 1.04 | .42 | .72 | 2.32 | 3.40 |
| LT370 T=1.05 | 1.92 | 1.87–1.95 | — | 2.15 | 1.69 | 95 | 3.12 | 3.27 | 1.37 | .85 | .58 | .88 | 2.12 | 3.13 |

### Dostępne wyniki kategorii według tur

| Model | Tura | Piśm. | Role | Wnios. | Mat. | Kod | Ekstr. | Ścisłe | Human. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Run15 | 1 | 4.27 | 3.23 | 1.73 | 2.31 | 1.10 | .93 | 3.17 | 2.97 |
| B250 | 1 | 3.50 | 2.83 | .97 | .69 | 1.30 | 1.10 | 1.40 | 2.20 |
| BP90 | 1 | 4.93 | 4.30 | 1.30 | 1.90 | .43 | 1.37 | — | — |
| Run15 | 2 | 1.97 | 3.83 | 2.37 | 1.13 | .80 | .93 | — | — |
| B250 | 2 | 1.30 | 2.52 | 1.50 | .76 | .63 | 1.17 | — | — |
| BP90 | 2 | 1.73 | 4.37 | 2.00 | .86 | .40 | .97 | — | — |

L50, przebieg 2, tura 1. Oceny przykładowych zadań wynosiły 84 e-mail 4/10, 104 rodzeństwo 1/10, 111 pole trójkąta 0/10, 123 HTML 0/10 i 148 ogrzewanie wody 3/10.

## Zmiany wag Run15 → L50 → LP90

`compare_recovery.py`, pliki `step_00090_weights_groups.csv` i `step_00090_weights_tensors.csv` obok LP90. Wartości w kolumnach L50 i LP90 to względne normy zmian w procentach względem Run15. Retained to współczynnik rzutu zmiany końcowej na zmianę L50.

| Grupa | cos Run15/L50 | cos Run15/LP90 | L50 % | LP90 % | cos aktualizacji | retained | changed % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Całość | .999982962 | .999980752 | .58385 | .62053 | -.18875 | .88765 | 46.50 |
| Attention | .999954247 | .999956967 | .95661 | .92774 | -.32188 | .82876 | 84.03 |
| Normy bloków | 1 | 1 | .000576 | .000328 | -.82965 | .40131 | .00862 |
| Dense MLP | .999946231 | .999949882 | 1.03717 | 1.00120 | -.30917 | .85321 | 86.06 |
| Embedding | .999992948 | .999990505 | .37564 | .43582 | -.08728 | .94048 | 52.09 |
| Final norm | 1 | 1 | 0 | 0 | — | — | 0 |
| LM head | 1 | .999995534 | 0 | .29943 | — | — | 47.19 |
| Routed | .999984011 | .999981428 | .56561 | .60954 | -.16773 | .89885 | 44.32 |
| Routery | 1 | 1 | 0 | 0 | — | — | 0 |
| Shared | .999934152 | .999935784 | 1.14898 | 1.13481 | -.27276 | .86469 | 87.23 |

## Sondy bez treningu

Wszystkie katalogi w tej sekcji są pod `L/`. Obliczenia i definicje w [PROBES.md](PROBES.md). Wspólne prefiksy, predykcja tokenu t ze stanu t−1. Cal to odpowiedzi Run15 z części walidacyjnej adaptera. Prompty mogą występować w treningu. Chat, kod i matematyka mają po 6 ręcznie przygotowanych kontynuacji z `probe_link.py`. NLL na cal mierzy prawdopodobieństwo odpowiedzi Run15. F-KL to KL(nauczyciel || uczeń), R-KL odwrotnie. Jednostką jest nat. CI95 z bootstrapu po odpowiedziach.

### D1 · Run15 i LT370

`diagnostics-370-20261225-124440`, commit `44ffb7e`. 128 cal, do 32 pozycji, 2048 kotwic, 12 próbek gradientów krawędzi i 8 krótkich próbek gradientów aktywacji na grupę, o ile dostępne.

| Macierz | Model | CKA | overlap@10 | shuffle@10 | PR |
|---|---|---:|---:|---:|---:|
| Embedding | Teacher | 1.000246 | 1 | .001172 | 268.89 |
| Embedding | Run15 | .418806 | .234668 | .000391 | 233.78 |
| Embedding | LT370 | .419277 | .234473 | .000439 | 233.73 |
| Head | Teacher | 1.000171 | 1 | .001318 | 30.02 |
| Head | Run15 | .206921 | .264648 | .000537 | 676.14 |
| Head | LT370 | .206885 | .264697 | .000537 | 676.23 |

Wartości CKA nauczyciela powyżej 1 pochodzą z pierwotnego obliczenia FP32. Później zmieniono precyzję redukcji. PR dotyczy próbki kotwic i znormalizowanych wierszy.

| Grupa | Model | R-KL | F-KL | top16 | fixed16 | Masa T | top1 | NLL | NLL T | H | Link | Swap R-KL | Swap NLL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cal | Run15 | .6977 | .4847 | .6431 | .6431 | .9631 | .7681 | .9063 | 1.6032 | .9113 | 1.0061 | .6844 | .9084 |
| cal | LT370 | .5443 | .5985 | .5040 | .5027 | .9642 | .7816 | 1.0645 | 1.6032 | .5565 | .9515 | .5468 | 1.0532 |
| chat | Run15 | .9841 | .6513 | .8710 | .8710 | .9015 | .6911 | 2.9666 | 2.8297 | 1.5558 | 1.0606 | .9599 | 2.9812 |
| chat | LT370 | .9938 | .7991 | .8790 | .8811 | .8998 | .6980 | 3.4269 | 2.8297 | 1.1777 | 1.0194 | 1.0097 | 3.4051 |
| kod | Run15 | .7091 | .4229 | .6750 | .6750 | .9779 | .7945 | 1.1521 | 1.2040 | .7641 | 1.3253 | .7053 | 1.1569 |
| kod | LT370 | .6395 | .4276 | .6171 | .6154 | .9771 | .7843 | 1.2565 | 1.2040 | .6652 | 1.2702 | .6342 | 1.2464 |
| mat. | Run15 | .6196 | .4173 | .6062 | .6062 | .9882 | .7755 | 1.3278 | 1.3323 | .6363 | 1.2447 | .6145 | 1.3214 |
| mat. | LT370 | .5305 | .4670 | .5177 | .5192 | .9869 | .7853 | 1.4963 | 1.3323 | .4895 | 1.1738 | .5244 | 1.4943 |

### D1 i D2 · geometria

Pary liczb w kolejności Run15 / LT370. Specific to cosinus dopasowany minus średnia po wszystkich niedopasowanych pozycjach tej samej odpowiedzi. Sufit dotyczy globalnego cosinusa. Nieskorelowana referencja hidden .208, delta .232.

| Grupa | Sygnał | Cos | Sufit | Shifted | Mismatch | Specific | Coherence | Negative mass |
|---|---|---|---:|---|---|---|---|---|
| cal | hidden | .677/.705 | .882 | .156/.167 | .093/.101 | .5836/.6040 | .723/.706 | .001/.006 |
| cal | delta | .406/.433 | .626 | .119/.130 | .072/.080 | .3339/.3534 | .495/.473 | .001/.002 |
| chat | hidden | .661/.681 | .875 | .270/.287 | .207/.220 | .4539/.4609 | .735/.723 | .001/.004 |
| chat | delta | .364/.387 | .598 | .190/.203 | .148/.160 | .2154/.2270 | .481/.468 | .001/.002 |
| kod | hidden | .506/.537 | .845 | .284/.314 | .186/.210 | .3199/.3274 | .758/.747 | .000/.000 |
| kod | delta | .253/.281 | .530 | .172/.197 | .120/.140 | .1329/.1408 | .456/.444 | .007/.008 |
| mat. | hidden | .544/.584 | .856 | .292/.327 | .233/.262 | .3115/.3223 | .760/.745 | .000/.000 |
| mat. | delta | .283/.318 | .553 | .187/.215 | .147/.173 | .1354/.1448 | .472/.456 | .000/.000 |

CI95 różnic LT370 minus Run15 na cal dla hidden specific [+0.0190,+0.0217], delta specific [+0.0185,+0.0205], R-KL [−0.1776,−0.1312], F-KL [+0.0916,+0.1363], H [−0.3798,−0.3270], Link [−0.0572,−0.0523].

### D1 · gradienty aktywacji

Trójki w kolejności wejście, blok 8, blok 16. Stosunek norm Link/OPD.

| Grupa | Model | Cos | Stosunek |
|---|---|---|---|
| cal | Run15 | .137 .206 .040 | .068 .020 .003 |
| cal | LT370 | .085 .145 .028 | .056 .020 .003 |
| chat | Run15 | .207 .255 .042 | .053 .022 .003 |
| chat | LT370 | .292 .242 .033 | .046 .021 .003 |
| kod | Run15 | .080 .088 .019 | .070 .023 .003 |
| kod | LT370 | .067 .101 .020 | .065 .024 .004 |
| mat. | Run15 | .086 .086 .022 | .097 .026 .005 |
| mat. | LT370 | −.059 .057 .016 | .092 .025 .004 |

### D2 · temperatura na stałych prefiksach

`diagnostics-temp-20261225-130245`. Kod `9740ea4`, raport odtworzony po poprawce `4ea2ea9`. Minimum F-KL na 64 parzystych indeksach cal. Tabela obejmuje pozostałe 64 i sondy. Nauczyciel T=1. Pary oznaczają T=1 / T dobrane, odpowiednio 1.10 i 1.40. Temperatura tutaj dotyczy pełnego softmaxu.

| Model | Grupa | F-KL | R-KL | NLL | H | H nauczyciela |
|---|---|---|---|---|---|---:|
| Run15 | cal | .5447/.5313 | .7728/.8448 | .9357/.9465 | .9616/1.1548 | .6570 |
| Run15 | chat | .6513/.6502 | .9841/1.0674 | 2.9666/2.8527 | 1.5558/1.8822 | 1.0749 |
| Run15 | kod | .4229/.4214 | .7091/.7872 | 1.1521/1.1241 | .7641/.9308 | .4383 |
| Run15 | mat. | .4173/.4015 | .6196/.6695 | 1.3278/1.2707 | .6363/.7695 | .4572 |
| LT370 | cal | .6924/.5364 | .6202/.7236 | 1.0978/1.0137 | .5723/1.0908 | .6570 |
| LT370 | chat | .7991/.7537 | .9938/1.3137 | 3.4269/2.9378 | 1.1777/2.3892 | 1.0749 |
| LT370 | kod | .4276/.4668 | .6395/1.0607 | 1.2565/1.1841 | .6652/1.4708 | .4383 |
| LT370 | mat. | .4670/.4050 | .5305/.7273 | 1.4963/1.2708 | .4895/1.0092 | .4572 |

### D3 · gradienty macierzy

`diagnostics-weights-20261225-131838/weights.jsonl`, commit `3872884`. Cal ma 8 odpowiedzi o indeksach 4, 5, 10, 11, 13, 14, 19, 23. Pozostałe grupy po 6. Pomiar przed AdamW. Kolumny ×k są cosinusami OPD z sumą OPD + k Link. Wartość 1 jest zaokrąglona.

| Model | Blok | Cal | Link | OPD | Cos | Link/OPD | ×1 | ×10 | ×30 | ×50 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Run15 | 1 | cały | .1249 | .8488 | .01697 | .1471 | .9894 | .5717 | .2367 | .1512 |
| Run15 | 1 | attn | .121 | .8131 | .01109 | .1489 | .9891 | .564 | .2288 | .1439 |
| Run15 | 1 | mlp | .03069 | .2435 | .09465 | .126 | .9924 | .6657 | .3393 | .2466 |
| Run15 | 8 | cały | .08042 | 1.576 | .2349 | .05103 | .9988 | .9143 | .6745 | .5419 |
| Run15 | 8 | attn | .07784 | 1.442 | .2365 | .05399 | .9987 | .9067 | .6602 | .5298 |
| Run15 | 8 | shared | .01535 | .4094 | .2651 | .03748 | .9994 | .95 | .7675 | .6379 |
| Run15 | 8 | routed | .01318 | .4873 | .2426 | .02704 | .9997 | .971 | .8355 | .7114 |
| Run15 | 16 | cały | .01398 | 1.23 | .05805 | .01137 | .9999 | .9937 | .9485 | .8765 |
| Run15 | 16 | attn | .01116 | .5483 | .1162 | .02036 | .9998 | .981 | .8701 | .7417 |
| Run15 | 16 | shared | .007834 | .8465 | .0233 | .009254 | 1 | .9958 | .964 | .9093 |
| Run15 | 16 | routed | .003076 | .7036 | .06111 | .004372 | 1 | .9991 | .9917 | .9776 |
| LT370 | 1 | cały | .08394 | .7817 | .03335 | .1074 | .9943 | .6945 | .3253 | .2146 |
| LT370 | 1 | attn | .08173 | .7436 | .0265 | .1099 | .9941 | .6836 | .3133 | .2041 |
| LT370 | 1 | mlp | .0191 | .2412 | .1254 | .0792 | .997 | .8135 | .4823 | .3559 |
| LT370 | 8 | cały | .07591 | 1.386 | .08757 | .05479 | .9985 | .8869 | .5727 | .4137 |
| LT370 | 8 | attn | .0727 | 1.228 | .08075 | .05921 | .9983 | .8713 | .5425 | .3872 |
| LT370 | 8 | shared | .01596 | .4111 | .1412 | .03882 | .9993 | .9396 | .7106 | .5526 |
| LT370 | 8 | routed | .01491 | .493 | .1463 | .03025 | .9996 | .9613 | .7837 | .6323 |
| LT370 | 16 | cały | .0404 | 1.462 | .01079 | .02763 | .9996 | .9641 | .7727 | .592 |
| LT370 | 16 | attn | .03012 | .4713 | −.0111 | .06392 | .998 | .8409 | .4546 | .2889 |
| LT370 | 16 | shared | .02672 | 1.236 | .02303 | .02162 | .9998 | .9776 | .8427 | .6881 |
| LT370 | 16 | routed | .003242 | .6226 | .01705 | .005208 | 1 | .9986 | .9881 | .968 |

| Grupa | Model | Cos bloków 1 / 8 / 16 | Link/OPD bloków 1 / 8 / 16 |
|---|---|---|---|
| mat. | Run15 | .0621 / −.049 / .05896 | .1918 / .06621 / .0284 |
| mat. | LT370 | −.03622 / −.2094 / .07001 | .1834 / .06727 / .02728 |
| kod | Run15 | −.01911 / .0214 / −.02387 | .1243 / .05747 / .0165 |
| kod | LT370 | −.05545 / .06839 / −.02771 | .1168 / .06227 / .01868 |
| chat | Run15 | .1877 / .2238 / .1074 | .06984 / .04185 / .009521 |
| chat | LT370 | .2902 / .3389 / .08135 | .062 / .03908 / .00709 |

D4, gradienty 16 bloków, tylko zaproponowano. Brak pomiaru.

### D5 · odczyt L50

`diagnostics-readout-20261225-133238/readout.jsonl`, commit `ccd8293`. Procrustes dopasowany na 256 oddzielnych odpowiedziach po final RMSNorm, bez zmiany skali. Do 32 pozycji na odpowiedź. Embed i last przywracają odpowiednio embeddingi i blok 16 z Run15, both oba. Shift dopasowuje średnią, rotate mapę ortogonalną, centered obie operacje. B-KL to KL(Run15 || wariant). Cosinusy i top1 względem Run15.

| Cal n=128 | Cos przed | Cos po | Norma | SD logitów | Dryf | B-KL | Top1 | F-KL | R-KL | H | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Run15 | 1 | 1 | 60.0442 | 2.5934 | 0 | 0 | 1 | .5060 | .7121 | .9161 | .9041 |
| L50 | .9392 | .9009 | 58.1424 | 2.6336 | .9200 | .3779 | .7697 | .8190 | 1.2188 | 1.0853 | 1.2663 |
| embed | .9399 | .9022 | 58.2321 | 2.6361 | .9148 | .3726 | .7714 | .8155 | 1.2026 | 1.0776 | 1.2609 |
| last | .9427 | .9059 | 57.5967 | 2.6331 | .8884 | .3408 | .7802 | .7772 | 1.1872 | 1.1230 | 1.2294 |
| both | .9435 | .9072 | 57.6838 | 2.6354 | .8829 | .3358 | .7812 | .7738 | 1.1726 | 1.1157 | 1.2247 |
| rotate | .9392 | .9042 | 58.1424 | 2.7150 | .9314 | .5024 | .7390 | .9500 | 1.3108 | .9981 | 1.3941 |
| shift | .9392 | .9058 | 57.4896 | 2.6013 | .8965 | .3829 | .7684 | .8272 | 1.2133 | 1.0648 | 1.2693 |
| centered | .9392 | .9042 | 57.5183 | 2.5982 | .8962 | .4428 | .7476 | .8896 | 1.2678 | 1.0509 | 1.3354 |

| Cal zmiana vs L50 | Δ B-KL [CI95] | Δ F-KL [CI95] | Δ NLL [CI95] |
|---|---|---|---|
| embed | −.0053 [−.0062,−.0045] | −.0034 [−.0045,−.0024] | −.0054 [−.0067,−.0042] |
| last | −.0371 [−.0408,−.0333] | −.0417 [−.0467,−.0369] | −.0369 [−.0421,−.0316] |
| both | −.0421 [−.0459,−.0383] | −.0451 [−.0501,−.0402] | −.0416 [−.0471,−.0362] |
| rotate | +.1245 [.1104,.1370] | +.1310 [.1147,.1463] | +.1278 [.1090,.1466] |
| shift | +.0051 [.0026,.0076] | +.0083 [.0046,.0119] | +.0030 [−.0020,.0077] |
| centered | +.0649 [.0570,.0724] | +.0707 [.0608,.0802] | +.0691 [.0568,.0815] |

Trójki oznaczają B-KL / F-KL / NLL. Po 6 odpowiedzi w każdej kategorii.

| Wariant | Chat | Kod | Matematyka |
|---|---|---|---|
| Run15 | 0/.6513/2.9666 | 0/.4229/1.1521 | 0/.4173/1.3278 |
| L50 | .3688/1.0820/3.3723 | .2524/.6934/1.4507 | .2228/.5942/1.5031 |
| embed | .3639/1.0763/3.3550 | .2437/.6868/1.4414 | .2167/.5872/1.4977 |
| last | .3415/1.0488/3.3216 | .2460/.6816/1.4328 | .2221/.5873/1.4973 |
| both | .3352/1.0395/3.3042 | .2376/.6754/1.4266 | .2158/.5808/1.4920 |
| rotate | .4935/1.2071/3.5030 | .2910/.7322/1.4703 | .2680/.6636/1.5104 |
| shift | .3895/1.1118/3.4140 | .2538/.7018/1.4415 | .2276/.6086/1.5141 |
| centered | .4496/1.1532/3.4751 | .2903/.7317/1.4645 | .2555/.6464/1.5209 |

### D6 · A i B, Link-50

Kod `a6980fe`, [procedura](PROBES.md#link-50-sweep). 32 odpowiedzi cal i po 6 dla chatu, kodu i matematyki, do 32 pozycji. Final RMSNorm i LM head Run15 i L50 były identyczne w precyzji odczytu. W katalogu `L/diagnostics-sweep-*/` są `results.md`, `summary.txt`, `spectra.json`, `projection.json`, `sweep.jsonl` i `settings.json`. Log konsoli obejmował A dla cal i B dla wszystkich grup. Pozostałe tabele A są na rigga.

#### B · Widmo LM head

Cały słownik tokenizera. Centrowanie po wierszach słownika. Unit rows oznacza normalizację wierszy przed centrowaniem, head oznacza macierz bez normalizacji wierszy, head_gain uwzględnia mnożniki końcowego RMSNorm. PR to odwrotność sumy kwadratów udziałów energii. Kolumny k podają skumulowany procent sumy kwadratów wartości singularnych.

| Model | Wariant | PR | k=1 | 8 | 32 | 128 | 256 |
|---|---|---:|---:|---:|---:|---:|---:|
| Uczeń | unit_rows | 1003.50 | 1.64 | 4.04 | 8.89 | 20.75 | 31.82 |
| Uczeń | head | 1049.71 | 1.55 | 3.84 | 8.52 | 20.18 | 31.16 |
| Uczeń | head_gain | 1074.96 | 1.46 | 3.75 | 8.47 | 20.19 | 31.20 |
| Nauczyciel | unit_rows | 30.06 | 15.44 | 31.80 | 42.67 | 55.45 | 62.37 |
| Nauczyciel | head | 29.04 | 15.50 | 32.49 | 42.39 | 54.42 | 61.29 |
| Nauczyciel | head_gain | 26.95 | 16.05 | 33.66 | 43.50 | 55.37 | 62.13 |

Udział energii head_gain w bazach PCA ostatniego bloku. Każda baza ma 256 wymiarów.

| Model | Hidden % | Delta % | Izotropowo 256/H % |
|---|---:|---:|---:|
| Uczeń | 21.91 | 19.96 | 12.50 |
| Nauczyciel | 12.13 | 16.37 | 6.25 |

Zmiana Run15 → L50 na cal. Drift to procent energii zmiany reprezentacji w pierwszych k kierunkach. Output drift waży kwadraty współczynników dodatkowo kwadratami wartości singularnych. Dla head wejściem jest stan po normie, dla head_gain stan jednostkowy przed mnożnikami normy.

| Macierz | Miara | k=1 | 8 | 32 | 128 | 256 |
|---|---|---:|---:|---:|---:|---:|
| head | drift | 0.08 | 2.46 | 7.64 | 18.61 | 28.17 |
| head | output drift | 1.88 | 12.55 | 27.62 | 47.23 | 59.16 |
| head_gain | drift | 0.07 | 1.69 | 7.04 | 17.36 | 26.18 |
| head_gain | output drift | 1.70 | 9.81 | 26.90 | 46.84 | 58.72 |

Od zmiany stanu przed RMSNorm odjęto jej rzut na bazę hidden PCA ucznia. Ponownie obliczono normę i logity. Ostatnia kolumna to stosunek energii wycentrowanej różnicy logitów względem Run15 po tej operacji do energii przed nią.

| Grupa | n | Zmiana stanu w PCA % | Pozostała energia różnicy logitów % |
|---|---:|---:|---:|
| cal | 32 | 52.40 | 42.52 |
| chat | 6 | 46.08 | 39.85 |
| kod | 6 | 47.07 | 46.74 |
| matematyka | 6 | 46.24 | 45.94 |

#### A · Podmiany na cal, n=32

Każdy wariant przywraca wskazane części Run15 w L50. Embedding pozostaje z L50 także w block_all. Całe bloki zawierają normy wewnętrzne, attention i MLP podmieniano bez tych norm. First i last oznaczają pierwsze i ostatnie k bloków. Top1 to zgodność z Run15. Δ F-KL względem L50 i punktowe CI95 pochodzą z 2000 sparowanych prób bootstrapowych. Wartości zaokrąglano oddzielnie. Pomiar na ustalonych prefiksach.

| Wariant | B-KL | F-KL | R-KL | NLL | Top1 | Δ F-KL | CI95 |
|---|---:|---:|---:|---:|---:|---:|---|
| run15 | 0.0000 | 0.4719 | 0.6741 | 0.7637 | 1.0000 | -0.3466 | [-0.4011, -0.2935] |
| link50 | 0.4046 | 0.8185 | 1.2505 | 1.1503 | 0.7753 | +0.0000 | [+0.0000, +0.0000] |
| block_01 | 0.3657 | 0.7874 | 1.1538 | 1.1130 | 0.7924 | -0.0311 | [-0.0403, -0.0227] |
| block_02 | 0.3772 | 0.7948 | 1.1862 | 1.1246 | 0.7860 | -0.0236 | [-0.0284, -0.0188] |
| block_03 | 0.3780 | 0.7944 | 1.1917 | 1.1240 | 0.7860 | -0.0241 | [-0.0283, -0.0199] |
| block_04 | 0.3631 | 0.7786 | 1.1660 | 1.1114 | 0.7939 | -0.0399 | [-0.0470, -0.0336] |
| block_05 | 0.3549 | 0.7722 | 1.1486 | 1.0990 | 0.7958 | -0.0462 | [-0.0539, -0.0389] |
| block_06 | 0.3488 | 0.7658 | 1.1386 | 1.0915 | 0.7948 | -0.0527 | [-0.0601, -0.0457] |
| block_07 | 0.3496 | 0.7684 | 1.1404 | 1.0935 | 0.7958 | -0.0501 | [-0.0566, -0.0433] |
| block_08 | 0.3287 | 0.7503 | 1.1143 | 1.0725 | 0.8007 | -0.0682 | [-0.0775, -0.0588] |
| block_09 | 0.3266 | 0.7498 | 1.1163 | 1.0706 | 0.8017 | -0.0687 | [-0.0782, -0.0597] |
| block_10 | 0.3102 | 0.7345 | 1.0830 | 1.0520 | 0.8149 | -0.0840 | [-0.0966, -0.0719] |
| block_11 | 0.3197 | 0.7394 | 1.0980 | 1.0655 | 0.8080 | -0.0791 | [-0.0905, -0.0679] |
| block_12 | 0.3237 | 0.7421 | 1.1153 | 1.0711 | 0.8002 | -0.0764 | [-0.0869, -0.0662] |
| block_13 | 0.3316 | 0.7529 | 1.1352 | 1.0782 | 0.8002 | -0.0656 | [-0.0755, -0.0566] |
| block_14 | 0.3445 | 0.7621 | 1.1607 | 1.0906 | 0.7934 | -0.0564 | [-0.0652, -0.0484] |
| block_15 | 0.3624 | 0.7785 | 1.1880 | 1.1088 | 0.7866 | -0.0399 | [-0.0465, -0.0336] |
| block_16 | 0.3602 | 0.7724 | 1.2029 | 1.1108 | 0.7939 | -0.0461 | [-0.0561, -0.0370] |
| block_all | 0.0005 | 0.4711 | 0.6737 | 0.7639 | 0.9951 | -0.3473 | [-0.4014, -0.2943] |
| attention_01 | 0.3716 | 0.7908 | 1.1680 | 1.1182 | 0.7924 | -0.0277 | [-0.0351, -0.0209] |
| attention_02 | 0.3887 | 0.8044 | 1.2125 | 1.1358 | 0.7812 | -0.0141 | [-0.0177, -0.0106] |
| attention_03 | 0.3870 | 0.8016 | 1.2098 | 1.1325 | 0.7841 | -0.0169 | [-0.0201, -0.0137] |
| attention_04 | 0.3812 | 0.7964 | 1.2003 | 1.1271 | 0.7841 | -0.0221 | [-0.0273, -0.0176] |
| attention_05 | 0.3753 | 0.7910 | 1.1909 | 1.1188 | 0.7890 | -0.0275 | [-0.0328, -0.0223] |
| attention_06 | 0.3702 | 0.7855 | 1.1794 | 1.1148 | 0.7909 | -0.0330 | [-0.0384, -0.0282] |
| attention_07 | 0.3769 | 0.7927 | 1.1925 | 1.1220 | 0.7860 | -0.0258 | [-0.0300, -0.0216] |
| attention_08 | 0.3611 | 0.7795 | 1.1670 | 1.1069 | 0.7899 | -0.0390 | [-0.0454, -0.0332] |
| attention_09 | 0.3603 | 0.7787 | 1.1745 | 1.1040 | 0.7919 | -0.0398 | [-0.0458, -0.0342] |
| attention_10 | 0.3558 | 0.7756 | 1.1556 | 1.0980 | 0.7958 | -0.0429 | [-0.0501, -0.0365] |
| attention_11 | 0.3632 | 0.7814 | 1.1718 | 1.1071 | 0.7875 | -0.0371 | [-0.0439, -0.0306] |
| attention_12 | 0.3633 | 0.7795 | 1.1729 | 1.1082 | 0.7919 | -0.0390 | [-0.0440, -0.0343] |
| attention_13 | 0.3706 | 0.7877 | 1.1899 | 1.1179 | 0.7890 | -0.0308 | [-0.0354, -0.0267] |
| attention_14 | 0.3701 | 0.7857 | 1.2027 | 1.1153 | 0.7860 | -0.0328 | [-0.0381, -0.0278] |
| attention_15 | 0.3835 | 0.7993 | 1.2179 | 1.1294 | 0.7802 | -0.0192 | [-0.0226, -0.0160] |
| attention_16 | 0.3798 | 0.7941 | 1.2156 | 1.1253 | 0.7851 | -0.0244 | [-0.0295, -0.0194] |
| attention_all | 0.0831 | 0.5320 | 0.7355 | 0.8373 | 0.9038 | -0.2865 | [-0.3286, -0.2474] |
| mlp_01 | 0.3957 | 0.8115 | 1.2251 | 1.1413 | 0.7773 | -0.0070 | [-0.0101, -0.0041] |
| mlp_02 | 0.3894 | 0.8049 | 1.2125 | 1.1358 | 0.7851 | -0.0136 | [-0.0165, -0.0107] |
| mlp_03 | 0.3940 | 0.8090 | 1.2224 | 1.1401 | 0.7773 | -0.0095 | [-0.0118, -0.0073] |
| mlp_04 | 0.3835 | 0.7976 | 1.2065 | 1.1290 | 0.7851 | -0.0209 | [-0.0249, -0.0174] |
| mlp_05 | 0.3796 | 0.7942 | 1.1988 | 1.1250 | 0.7851 | -0.0242 | [-0.0286, -0.0202] |
| mlp_06 | 0.3787 | 0.7945 | 1.1982 | 1.1233 | 0.7851 | -0.0240 | [-0.0281, -0.0201] |
| mlp_07 | 0.3756 | 0.7918 | 1.1956 | 1.1203 | 0.7851 | -0.0267 | [-0.0304, -0.0229] |
| mlp_08 | 0.3673 | 0.7848 | 1.1856 | 1.1093 | 0.7880 | -0.0337 | [-0.0385, -0.0288] |
| mlp_09 | 0.3668 | 0.7855 | 1.1848 | 1.1122 | 0.7909 | -0.0329 | [-0.0371, -0.0289] |
| mlp_10 | 0.3544 | 0.7727 | 1.1658 | 1.1020 | 0.7929 | -0.0458 | [-0.0523, -0.0392] |
| mlp_11 | 0.3571 | 0.7736 | 1.1687 | 1.1026 | 0.7929 | -0.0449 | [-0.0506, -0.0393] |
| mlp_12 | 0.3619 | 0.7777 | 1.1866 | 1.1104 | 0.7880 | -0.0408 | [-0.0467, -0.0349] |
| mlp_13 | 0.3628 | 0.7814 | 1.1891 | 1.1074 | 0.7856 | -0.0371 | [-0.0434, -0.0314] |
| mlp_14 | 0.3763 | 0.7915 | 1.2039 | 1.1219 | 0.7841 | -0.0269 | [-0.0317, -0.0224] |
| mlp_15 | 0.3822 | 0.7964 | 1.2171 | 1.1265 | 0.7851 | -0.0221 | [-0.0264, -0.0182] |
| mlp_16 | 0.3826 | 0.7942 | 1.2318 | 1.1332 | 0.7890 | -0.0243 | [-0.0302, -0.0187] |
| mlp_all | 0.0919 | 0.5370 | 0.7833 | 0.8476 | 0.8989 | -0.2815 | [-0.3208, -0.2422] |
| first_2 | 0.3474 | 0.7695 | 1.1119 | 1.0971 | 0.7934 | -0.0490 | [-0.0609, -0.0377] |
| last_2 | 0.3244 | 0.7385 | 1.1519 | 1.0765 | 0.8032 | -0.0800 | [-0.0943, -0.0665] |
| first_4 | 0.3066 | 0.7295 | 1.0346 | 1.0612 | 0.8105 | -0.0890 | [-0.1056, -0.0740] |
| last_4 | 0.2304 | 0.6567 | 1.0169 | 0.9836 | 0.8408 | -0.1618 | [-0.1875, -0.1379] |
| first_6 | 0.2417 | 0.6693 | 0.9309 | 0.9979 | 0.8330 | -0.1492 | [-0.1748, -0.1268] |
| last_6 | 0.1430 | 0.5767 | 0.8812 | 0.8968 | 0.8779 | -0.2418 | [-0.2785, -0.2064] |
| first_8 | 0.1728 | 0.6084 | 0.8310 | 0.9284 | 0.8618 | -0.2101 | [-0.2426, -0.1801] |
| last_8 | 0.0732 | 0.5224 | 0.7807 | 0.8266 | 0.9121 | -0.2961 | [-0.3438, -0.2496] |
| first_12 | 0.0375 | 0.4970 | 0.6709 | 0.7891 | 0.9326 | -0.3215 | [-0.3698, -0.2745] |
| last_12 | 0.0158 | 0.4804 | 0.7011 | 0.7730 | 0.9648 | -0.3381 | [-0.3912, -0.2852] |

## Próby techniczne

8 GPU. SGLang na GPU 0, teacher na GPU 1, trening na 2–7. PyTorch treningu 2.14.1+cu132, SGLang 0.5.13.post1 z PyTorch 2.11.0+cu130. Wspólny runtime NCCL 2.30.7. SHM wyłączone, P2P SYS, CUMEM wyłączone na obu końcach. Początkowy NCCL 2.28.9 po stronie SGLang, blokady bootstrap, potem błąd invalid argument przy niespójnych ustawieniach CUMEM. Generacja używała CUDA graphs.

| Próba | Pomiar |
|---|---|
| Bridge 6, oijhwrfp | 3 kroki, sync przez dysk 43.3 / 46.9 / 44.2 s, eval K3 .6313 → .6322 |
| Bridge 256, 1vydsxhn | Zatrzymanie w synchronizacji, ncclCommSplit |
| Bridge 256, kqu1pirw | NCCL 7.67 GiB w 8.5 s, OOM podczas backward w kroku 2 |
| MoE checkpointing, 4tk80b08 | 3 kroki, krok 2 allocated 17.08 i reserved 23.02 GiB, ostrzeżenia alokatora |
| Expandable segments, ostkfv4i | 3 kroki, krok 2 allocated 17.07 i reserved 18.61 GiB, 0 retries |
| Sampled OPD, iy6pu5el | Krok 3 grad norm 2.6174, eval K1 .8340 i K3 .8011 |
| PowerOPD, 6456p6un | Krok 2 grad norm .1310, reward SD .2221, trening 84.2 s, sync 8.5 s |
| Link, ff95alrq | Krok 3 loss .9885, eval K1 .5592 i K3 .7460, trening 81.8 s |
| L50 → PowerOPD FSDP | Przerwano około kroku 16. PP6 rozpoczęto ponownie od L50 |
| PP6 PowerOPD, 08uhtgkd | Krok 2 generacja 8.98 s, teacher 20.87 s, trening 39.8 s, sync 5.3 s |
| PP6 Link + Top16, aow4fr0f | Krok 3 Link 1.01288, Top16 .60078, rollout 34.7 s, trening 52.8 s, sync 5.2 s, bez zapisu wag |

PP6 używał 32 mikrobatchy po 8 sekwencji przy globalnym batchu 256. Próby na 8 promptach miały charakter techniczny. Czasy pochodzą z różnych batchy.
