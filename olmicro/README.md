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

## D35 · Kontynuacja od D33-100

`bash olmicro/run.sh d35` uruchamia dwie próbne aktualizacje bez zapisu, ponownie ładuje D33-100 i wykonuje kroki 101–500. Domyślne źródło to `runs/d33-rms-normalized-20261229-014317/step_00100` pod OL_ROOT. Opcjonalnie ustaw D33_CKPT na pełną ścieżkę do eksportu. Obok katalogu kroku muszą być args.json i metrics.jsonl. Przed treningiem skrypt sprawdza NLL względem logu D33 z tolerancją 0,001.

Eksport zawiera wagi BF16. Odtwarzamy z nich kopie FP32, zaczynamy ze świeżym AdamW i przez pięć aktualizacji zwiększamy LR do 1e-5. Losowanie prefiksów pomija wcześniejsze 6400 losowań, a generacja używa nowego ziarna. Liczniki tokenów obejmują D33. Cel pozostaje taki jak w D33.

Na ośmiu GPU batch 256 daje 32 równoległe odpowiedzi na kartę, a nauczyciel i uczeń przetwarzają je po 8 z akumulacją gradientów. Wariant mniejszy uruchamia `bash olmicro/run.sh d35 --batch 128`. Przy 256 dodatkowe 400 aktualizacji to 102400 odpowiedzi. Pozycje po EOS pomijamy w stracie. `rollout_tokens_per_second` obejmuje wszystkie generowane pozycje, a `valid_tokens_per_second` liczy ważne tokeny odpowiedzi na sekundę całego kroku bez ewaluacji i zapisu. Czasy generacji i treningu to maksima po kartach.

Ewaluacja w krokach 100, 101, 105 i co 10 mierzy DSS, DTT, DST, DTS według D34 oraz kosinus ostatniej warstwy. Główna metryka pozostaje DSS z punktem odniesienia SSS sprzed D33. Co 10 kroków aktualizujemy rolling, końcowy eksport trafia do step_00500.

## D36 · Podmiana embeddingów bez treningu

`bash olmicro/run.sh d36` mierzy NLL na oknach D34 na jednej karcie. Domyślnie czyta D33-100 z tego samego katalogu co D35. Inny katalog eksportu można wskazać jako argument. Wynik trafia do `runs/d36-*/report.json`. Skrypt przywraca moduły po każdej próbie i nie zapisuje wag.

Do trzech liter D34 dodajemy z przodu źródło embeddingów. TSTT i TDTT używają wejścia oraz wyjścia nauczyciela z blokami odpowiednio studenta 20B i D33-100. TSSS i TDSS zachowują wyjście studenta. STTT sprawdza wpływ wejścia studenta na nauczyciela. Trzyliterowe kontrole zachowują własne embeddingi.

`TDTT_minus_TSTT` porównuje bloki przy identycznym wejściu i wyjściu. Ujemna różnica oznacza niższy NLL po D33. `TSTT_minus_SSS` mierzy samą podmianę u pierwotnego studenta. Planowany trening po sondzie zaczyna od kroku 0 z blokami studenta 20B, a D33-100 służy wyłącznie do porównania w sondzie.

## Archiwizacja pilotów po D36

Na rigga ze standardowym logowaniem HF uruchom z katalogu repozytorium

```bash
/media/nvme_2tb/maked/olmicro_oprd/.venv/bin/python olmicro/archive100.py --publish-and-clean
```

Skrypt publikuje dwa publiczne modele RockTheBoat z D32 i D33. Po sprawdzeniu obu rewizji i lokalnych SHA-256 usuwa wagi oraz znaczniki kompletności tylko z obu step_00100. Zachowuje hf_verified.json, logi i rolling/step_00090. Ponowne uruchomienie D35 lub sond na D33 wymaga wtedy odtworzenia wag D33 i znacznika.

## D37 · Wejście i wyjście nauczyciela od kroku 0

`bash olmicro/run.sh d37` wykonuje dwukrokowy smoke test i zaczyna właściwy trening od oryginalnego studenta 20B ze świeżym AdamW. Kopiuje i zamraża embed_tokens, końcowy RMSNorm i lm_head nauczyciela 1000B. Tak jak w TSTT z D36 wejściowy embed_norm pochodzi od studenta. Uczy się razem z 15 blokami. Kontrola pełnego kroku 0 wymaga odtworzenia TSTT (NLL 8,01548 z tolerancją 0,001). D33 nie jest potrzebny.

Cel to MSE po normalizacji RMS jak w D33. Batch globalny 256, mikrobatche po 8, LR 1e-5 po pięciu krokach rozgrzewki. Ewaluacja po 1, 5 i co 25 kroków oraz na końcu. gap_closed_pct odnosi się do oryginalnego studenta (SSS), hybrid_gap_closed_pct do TSTT. Ujemne delta_vs_student oznacza wynik lepszy od SSS.

Domyślnie kończymy po 2000 krokach lub po około ośmiu godzinach od startu launchera. Ranga 0 rezerwuje 90 s i średni czas kroku na zakończenie, synchronizuje decyzję i uruchamia końcowy pomiar oraz zapis pod faktycznym numerem kroku. Jest to limit miękki. Opcja `--hours 0` wyłącza limit. Rolling co 50 kroków, osobny końcowy eksport HF, bez uploadu. Potrzeba ok. 3,3 GB na wagi i zapasu na logi.

## D38 · CPT 200k × 2048 od D37-2130

Na rigga uruchom `bash olmicro/run.sh d38`. Źródłem jest `runs/teacher-io-d37-train-20261229-022508/step_02130`. Skrypt wykonuje dwa próbne kroki bez zapisu, ponownie ładuje eksport i zaczyna CPT ze świeżym AdamW. Oba uruchomienia sprawdzają początkowe NLL 4,57659 z tolerancją 0,001 na tych samych 128 oknach WikiText-2 test co D37.

Próbka zawiera 200 000 okien po 2048 predykcji z [Dolma 3 Mix 150B](https://huggingface.co/datasets/allenai/dolma3_mix-150B-1025), oficjalnej próbki [miksu pretreningowego 6T](https://huggingface.co/datasets/allenai/dolma3_mix-6T). Skrypt instaluje zstandard w venv w razie potrzeby, czyta początki 84 plików (plus rezerwa dla krótkich plików) z ustalonej rewizji, tokenizuje tekst tokenizerem Olmicro, oddziela dokumenty EOS i tasuje okna przed CPT. Liczby okien odpowiadają proporcjom tokenów sześciu źródeł z karty 150B. Wewnątrz źródeł jest to mała próbka tematyczna, w tym olmOCR z kategorii science_math_and_technology. Lista plików jest w dolma_shards.json. Skrypt zachowuje d38-dolma3-200k-ctx2048.npy i manifest d38-dolma3-200k-ctx2048.json z sumą SHA-256 w OL_ROOT. WikiText-2 służy w D38 tylko do ewaluacji. Nie sprawdzamy nakładania się treści obu korpusów. Łącznie 409 600 000 celów. Trenujemy wszystkie wagi przez CE, również embeddingi, końcową normę i głowicę. Nie generujemy rolloutów. Batch 64, mikrobatch 1 na GPU, 3125 aktualizacji, LR 1e-5 po pięciu krokach rozgrzewki.

Ewaluacja po 1, 5, co 20 i na końcu. Ujemne delta_vs_d37 oznacza poprawę względem źródła, ujemne delta_vs_student oznacza zejście poniżej 3,22285. Rolling co 50 i osobny końcowy step_03125 w nowym katalogu. Zysk względem samego CPT wymaga odrębnej kontroli z oryginalnego studenta.

Każdy przykład zawiera 2049 tokenów do utworzenia wejścia i celu z przesunięciem o jeden. Bloki modelu przetwarzają 2048 pozycji razem, głowica i CE liczą stratę po 256 pozycji z rekalkulacją w backward. Zbiór jest mapowany z dysku. Wymaga około 1,64 GB plus 3,3 GB na dwa eksporty i zapas na logi. Nie ma limitu czasu.

## Archiwizacja D38-850

Po zatrzymaniu D38 uruchom z repozytorium na rigga `/media/nvme_2tb/maked/olmicro_oprd/.venv/bin/python olmicro/archive_d38.py`. Skrypt sprawdza ostatni przebieg D38 z kontekstem 2048 i publikuje wyłącznie rolling/step_00850 w publicznym repo RockTheBoat/olmicro-810m-OPRD-D38-CPT-850. Weryfikuje zdalne pliki i zachowuje lokalne wagi z potwierdzeniem hf_verified.json.

## D39 · Offline RD z CPT na Dolma 3

`bash olmicro/run.sh d39` uruchamia dwie próbne aktualizacje, po czym ładuje od nowa oryginalnego studenta 20B i zamrożonego nauczyciela 1000B. Używa przygotowanego przez D38 miksu 200k × 2048 w tej samej kolejności. Student zachowuje własne embeddingi, normy i głowicę. Wszystkie jego parametry są trenowane. Nauczyciel wyznacza cele podczas treningu na tych samych prefiksach z korpusu. Nie ma generowania sekwencji ani cache aktywacji nauczyciela na dysku.

RD liczy surowe MSE w FP32 na wyjściach 15 bloków bez dodatkowej normalizacji RMS ani L2, zgodnie z [porównaniem wektorów w OPRD-Vanilla](https://github.com/ShenzhiYang2000/OPRD/blob/e1f7d228d35cb44c34975ea87c1cdae0f0c37081/verl/verl/utils/rep_distillation.py#L336-L357). Wszystkie okna mają po 2048 pozycji, więc średnia po oknach i pozycjach daje każdemu tokenowi równą wagę. CPT używa CE kolejnego tokenu. Każdy krok ma osobne przebiegi RD i CE, akumulację i uśrednienie DDP. Dla gradientów całego studenta skala RD wynosi 9 × norma CE / norma RD. Następnie sumujemy gradienty, przycinamy normę do 1 i wykonujemy krok AdamW. Udział CPT 10% dotyczy sumy norm przed dodaniem gradientów. Głowicę i końcową normę aktualizuje tylko CE. Przy dwóch przebiegach ostrzeżenie find_unused_parameters podczas CE jest oczekiwane.

Domyślnie LR 2e-5 po 5 krokach warmupu, batch 64, mikrobatch 1, 3125 aktualizacji. Ewaluacja po 1, 5, co 20 i na końcu. Rolling co 50 i osobny końcowy eksport. W logach śledź eval_nll, rd_mse, cpt_nll, rd_scale, rd_norm, ce_norm oraz grad_share_cpt. Skala RD się zmienia, więc łączna loss ma zmienne wagi. Ujemna delta_vs_student oznacza poprawę względem 3,22285. NLL nauczyciela wynosi 2,82884.

### D39 z DiLoCo na rigga

- `bash olmicro/run.sh bench-diloco` porównuje DDP i DiLoCo na identycznych oknach. Każdy wariant ładuje studenta od nowa i sprawdza początkowe NLL. Po dwóch krokach rozgrzewki (z synchronizacją) mierzy 16 kroków z kosztem komunikacji. Raportuje globalne tokeny/s, czas i stosunek przepustowości. Bez W&B i eksportu wag. Wyniki zostają w runs/bench-*/{ddp,local}/metrics.jsonl.
- `bash olmicro/run.sh diloco` wykonuje dwukrokową próbę, potem startuje od czystego studenta. Domyślnie każda z 8 kart wykonuje lokalny krok AdamW na 8 oknach. RD i CPT są balansowane lokalnie 90/10, logi treningowe dotyczą rangi 0. Co 16 kroków ranga 0 liczy różnicę między poprzednimi wspólnymi wagami a średnią lokalnych wag FP32, wykonuje krok SGD Nesterova (LR 0,7, momentum 0,9) i rozsyła nowe wagi. Momenty AdamW pozostają lokalne. Stan zewnętrzny zajmuje ok. 6 GiB RAM na randze 0. Warto umieścić kartę x8 jako pierwszą w CUDA_VISIBLE_DEVICES.
- Globalny eval po pierwszej synchronizacji, co 32 kroki i na końcu. Rolling co 64 kroki. Ostatnie 5 kroków też kończy się synchronizacją przed eksportem step_03125. Eksport obejmuje model bez stanów optymalizatorów. Przy zmianie `--local-steps` okresy ewaluacji i zapisu muszą być jego wielokrotnościami. Wariant z krótszym interwałem można uruchomić przez `bash olmicro/run.sh diloco --local-steps 8`.

Porównuj również eval_nll przy tej samej liczbie tokenów. Lokalne kroki zmieniają przebieg optymalizacji, więc sam pomiar przepustowości nie rozstrzyga czasu do osiągnięcia zadanej jakości.

## D40 · Flex-KD na Olmicro 810M 20B i 1T

Z katalogu głównego na rigga uruchom `bash olmicro/run.sh d40`. Wymaga ośmiu GPU, przygotowanej pary z pair.json i cache Dolma z D38. Po dwóch krokach smoke bez eksportu trening startuje ponownie od studenta 20,97B z zamrożonym nauczycielem 1001,39B. DDP, batch 8, po jednym oknie 2048 na GPU, Adam 5e-6 bez warmupu, weight decay 1e-6, clip 1. Pilot obejmuje 500 kroków (4 000 okien, 8 192 000 pozycji). Eval na WikiText-2 po 1, 5, co 20 i na końcu. Eksport rotacyjny co 50 oraz osobny step_00500. Bez stanów optymalizatora.

Stosujemy równania 1–7 i składniki celu generatywnego z dodatku B.2 [Flex-KD](https://arxiv.org/html/2507.10155v1). To adaptacja do checkpointów bazowych na stałych prefiksach Dolma. Pomijamy wstępny fine-tuning instrukcyjny i skracamy 5000 kroków do 500. Dla atrybucji przyjmujemy jako wyjście logarytm prawdopodobieństwa rzeczywistego kolejnego tokenu. Ranking powstaje raz ze średnich wartości bezwzględnych gradientów względem ostatniego stanu po normie, przed lm_head, na pierwszych 128 oknach treningowych (smoke 8). Plik ranking.json zawiera kolejność i wyniki. Przy równych szerokościach 1024 wybieramy wszystkie współrzędne nauczyciela w kolejności malejącej ważności. To test permutacji i korelacji, bez redukcji liczby cech.

Trening minimalizuje reverse_kl + 0,05 × flex_sum. Reverse KL studenta względem nauczyciela obejmuje pełny słownik w oryginalnym układzie głowic. flex_sum to suma po cechach kwadratów odchyleń niecentrowanych korelacji od 1. Korelacje liczymy po wszystkich pozycjach globalnego batcha. Współczynnik 0,05 nie określa procentu gradientu. Brak CE w celu treningowym, projektora, dopasowania warstw, DiLoCo i dynamicznego balansowania. Kontrolę samego reverse KL można uruchomić przez `bash olmicro/run.sh d40 --flex-alpha 0`. Wyniki porównuj po eval_nll względem startu 3,22285 i kontroli przy tej samej liczbie kroków.

## Dolma · ewaluacja D40 i D41

`bash olmicro/run.sh dolma-eval` porównuje bazowe checkpointy 20B i 1T oraz oba step_00500 z 29 grudnia 2026 (200335 z Flex-KD i 214225 z samym reverse KL). Skrypt odtwarza losowanie z obu args.json, wyklucza sumę zbiorów indeksów treningowych i kalibracyjnych i wybiera 512 wspólnych okien z cache D38 (seed 4021, kontekst 2048). Nie sprawdza duplikatów tekstu między oknami ani obecności w oryginalnym pretrainingu. Opcja --windows zmienia liczebność próby.

W runs/heldout-dolma-eval-*/report.json zapisuje indeksy, NLL każdego okna, perplexity jako exp ze średniego NLL oraz oba kierunki KL i zgodność top-1 z nauczycielem na pełnym słowniku. Delta to NLL modelu minus NLL studenta. SE jest orientacyjnym błędem standardowym sparowanych różnic po oknach, przy założeniu ich niezależności.

## D42 i D43 · geometria przyrostów residual stream

Z katalogu repozytorium na rigga wykonaj kolejno:

```bash
bash olmicro/run.sh d42
bash olmicro/run.sh d43
```

D42 używa zamrożonej pary 20B i 1T. Odtwarza kolejność Dolma z D41 (seed 221). Pierwsze 96 okien służy do dopasowania, kolejne 32 do kontroli dopasowania. Wszystkie są częścią 4000 okien treningowych, poza zestawem dolma-eval. CKA liczymy osobno w każdym oknie po 2048 pozycjach, centrując cechy po tokenach. Raportujemy średnią liniową CKA z normalizowanych macierzy Grama. Kontrola shuffled losowo permutuje pozycje nauczyciela w oknie i zachowuje jego wewnętrzną geometrię. To punkt odniesienia dla obciążenia estymatora, bez korekty wag.

- Residual obejmuje wyjścia 15 bloków przed końcową normą. Delta to wyjście minus wejście fragmentu sieci, z uwzględnieniem rzeczywistego wejścia pierwszego bloku. Różnice liczymy w FP32 z aktywacji BF16.
- Macierze 15×15 i 53×53 w CSV mają ucznia w wierszach i nauczyciela w kolumnach. Zakresy 1–2 oznaczają bloki 1 i 2 włącznie. Badamy wszystkie długości 1, 2, 3 i 5. Porównanie typów bloków obejmuje przekątną. Dla każdej pojedynczej warstwy studenta wybieramy najlepszą warstwę nauczyciela na 96 oknach. Na tych samych oknach dopasowujemy ortogonalną transformację Procrustesa. Na 32 oknach mierzymy wycentrowany cosinus przed i po transformacji. JSON zawiera najpierw 15 wyników residual, potem 15 delta.
- Po zakończeniu audytu runs/d42-latest.json wskazuje na report.json w katalogu audytu. Można wskazać inny raport przez D42_MAP. D43 używa wyłącznie CKA pojedynczych przyrostów z części fit. Wagi to softmax każdego wiersza CKA z temperaturą 0,05. Są stałe i dopuszczają współdzielenie warstwy nauczyciela. Procrustes i dłuższe fragmenty służą wyłącznie diagnostyce.

D43 po dwukrokowej próbie zaczyna od czystego studenta. Cel to pełny reverse KL z D41 plus 0,5 razy średnia ważona strata 1 − CKA przyrostów. Współczynnik można zmienić przez --delta-alpha. Brak projektora i CE. Adam 5e-6, 8 GPU DDP, jedno okno na kartę, 500 kroków, 8 192 000 pozycji. WikiText po 1, 5 i co 20 kroków. Rolling co 50 i osobny końcowy eksport. Po nim automatycznie rusza porównanie na Dolma z D40 i D41, które wymaga zachowania ich step_00500. Aby ponowić samą ewaluację, użyj `bash olmicro/run.sh dolma-eval --d43 /ścieżka/do/katalogu-przebiegu`. Ujemna delta D43 względem D41 oznacza niższe NLL na tej samej próbce. Raportowanie SE pomija zmienność między treningami.

D42 porównuje także U-CKA, czyli normalizację estymatorów HSIC z U-centrowaniem i wyzerowaną przekątną. Korekta nie gwarantuje nieobciążoności ilorazu ani niezależności tokenów. Pliki u_residual i u_delta zawierają pełne macierze. W logach changed vs CKA liczy zmiany najlepszego dopasowania po korekcie, a stable fit/check liczy powtórzone wybory na innych oknach. `bash olmicro/run.sh d43 --debiased` używa U-CKA zarówno w wagach jak i w stracie. Wymaga raportu z obu metod. Bez flagi D43 używa standardowego liniowego CKA.

### D43 gradient audit

Run `bash olmicro/run.sh d43-audit` on the training host with the original
GPU count. By default this reads the latest completed D43 run. Pass
`--run /absolute/path/to/run` or `--batches 1 151 301 451` to override.
The table summarizes actual training logs. The probes recompute gradients
on the same batches for the original student and each surviving snapshot.
Only batch s+1 replays the update following snapshot s. Separate backward
passes and FP32 cross-rank averaging may differ slightly from BF16 DDP.
Share is the mean per-batch weighted geometry norm divided by the sum of
both component norms (before clipping and Adam). Cosine measures direction
agreement. The JSON includes per-block measurements. No weights are updated.

D44 repeats D43 from the original student with U-CKA and fixed alpha 10.
Run `bash olmicro/run.sh d44` for smoke, training and paired Dolma evaluation
against D41. Use the same D42 map as D43. Run `bash olmicro/run.sh d44-audit`
for gradient diagnostics.

### Periodic Dolma validation

D40/D41 and D43/D44 log held-out Dolma at every WikiText evaluation, including
step zero. The default 512 windows (seed 4021) match the final report for the
standard training split. The smoke run uses up to one window per rank.
Use `--dolma-windows 128` for a faster prefix or change `--eval-every` to
control both datasets. The separate final report still defaults to 512 windows.
See `dolma_nll`, `dolma_ppl`, `dolma_delta_vs_student`, `dolma_paired_se`,
`dolma_teacher_nll` and `dolma_gap_closed_pct` in metrics.jsonl and W&B.
The gap is reported when the teacher beats the initial student. Window IDs
are recorded in args.json. The existing `eval_nll` remains WikiText.

### D45 · OPRD-Link v0.2 on Olmicro

Run `bash olmicro/run.sh d45` on eight GPUs. The wrapper runs a two-update
smoke test with 32 calibration prompts, then fits a fresh adapter and starts
from the unmodified 20.97B-token student. The teacher is the 1001.39B-token
snapshot. The final paired report also needs the existing D40 and D41 runs.

This follows Poziomka V2-100. Each of 100 AdamW updates uses 64 Dolma
prefixes of 128 tokens, one fresh student continuation per prefix, up to 256
tokens through the first EOS, and LR 1e-5 with five warmup updates. All
student parameters train. Only the teacher and calibration maps stay frozen.
The default 512 Dolma evaluation windows are reserved before selecting
prompts. The first 4096 training prefixes also supply independent calibration
rollouts. Within calibration, 80% fit the transforms and 20% select transport
plans. The launcher stores prompt indices, plans.json and components.pt.
The 8 ranks generate in parallel. Rank zero fits the adapter using the
original Link calibration code while other ranks wait.

For each of hidden, delta, attention and FFN we fit 256D PCA, Procrustes,
four channel permutations of width eight and a balanced 15 by 15 transport
plan. Weight signatures and activation cross-moments inform the permutations.
Attention includes Gated DeltaNet and full attention outputs before post-norm.
Training uses hidden (8), attention (6), local FFN replay (25), student
Top-16 reverse KL (1), and cosine relation MSE for embedding and output
tables (50 each). Delta is a calibration diagnostic. FFN replay detaches
the module input. Geometry and KL are averaged over valid response tokens
across ranks. Both tables use 1024 shared anchors and up to 2048 active IDs.
No U-CKA, Var or CPT loss. Evaluation runs at 0, 1, 5 and every 20 updates.
Rolling weights at 50 and final weights at 100. D41 comparisons use the same
held-out windows with different training data and budgets.

### D46 · late Olmicro checkpoints

Run `bash olmicro/run.sh d46-baseline` for the paired Dolma comparison alone.
Run `bash olmicro/run.sh d46` for the full D45 recipe with a fresh adapter.
Both commands prepare stage1-step0181000 (948,961,280,000 tokens) in
`student-181000`, verifying the pinned weight digest and identical support
files. The teacher remains stage1-step0191000 (1,001,390,080,000 tokens).
The original student and D45 weights are untouched. Periodic and final Dolma
evaluations use the D45 holdout. Inspect absolute paired NLL differences
and SE first, since the initial gap may be close to zero. The final report
compares only this pair and D46, without loading D40 or D41.

### D47 — frozen Link and residual updates

Run `bash olmicro/run.sh d47` after D46 calibration. This reads the latest
`link-d46-train-*/components.pt` or the D46 directory supplied with
`--run /absolute/path`. No updates, rollouts or new model files. By default
each GPU takes independent windows from the same 16 held-out Dolma windows
(`--windows 16 --tokens 256`, first 256 predictions per window). These
short prefixes are a diagnostic sample and the NLL is not directly
comparable with full-window evaluation.

Each row evaluates the same text along the straight weight segment from
student (0) to teacher (1), with BF16 parameters and fixed D46 calibration.
Raw MSE and delta U-CKA loss (1 minus similarity) compare corresponding
layers directly. Delta is block output minus input before final normalization.
The diag rows retain the adapter and give each same-index pair mass 1/L.
The link rows use all calibrated transport edges. Link FFN uses detached
local inputs as in D46. Raw FFN propagates through earlier layers. The d46
row includes top-16 reverse KL, hidden, attention, local FFN and endpoint
relations, excluding delta. Top-16 support and vocabulary samples are
fixed per window at the student endpoint.

The table reports mean per-window cosines at the student. Positive cosCE
means agreement with next-token CE gradients. Positive cosStep means
descent points toward teacher weights. norm@T measures the gradient at
teacher weights. A nonzero value can reflect calibration mismatch, rounding
or the local FFN stop-gradient. A sampled segment cannot prove a minimum.
See `report.json` under `mean_per_window → 0 or 1 → grad → loss name` for
layer and parameter group results. Undefined cosines are null and omitted
from means. Individual window files allow paired comparisons.

### D48 — late Olmicro queue

Optional cleanup runs separately on rigga from the repository root.

```bash
ROOT=/media/nvme_2tb/maked/olmicro_oprd
"$ROOT/.venv/bin/python" olmicro/clean_rolling.py --clean-rolling
```

Cleanup removes the latest rolling weights, marker
and latest symlink only for completed D40–D46 training runs with a later
final export of matching file size and tensor shapes. These intermediate
weights are not backed up by this command. No model uploads. Keep the
D46 adapter, original checkpoints and Dolma mix. Five final BF16 exports
take roughly 8 GiB. The runner checks for 4 GiB free before each job.

Start the queue with `bash olmicro/run.sh d48`. There is no wall-clock limit.
Delta, direct, PCA and channels run before control. The final control
supplies paired comparisons for each completed variant in summary.json.

D47 found that even diagonal attention loss increased from 75% to 100%
teacher weights. D48 uses symmetric coordinates and records hidden,
attention and FFN separately along the interpolation path. Each component
must pass the teacher loss and gradient checks. The D47 report is optional.
The audit uses 16 D46 calibration prefixes for interpolation and gradients.
It also scores the unmodified late student, teacher and 50/50 weight merge
on all 512 reserved Dolma windows of 2048 predictions. Each independent
run starts at the late student with the same seed, 64 prompts/update, 128
prefix tokens, up to 256 generated tokens, AdamW peak LR 5e-6 and 200
updates. All runs keep D46 top-16 and embedding/head relations. Control
omits block losses. Delta compares block updates globally and in contiguous
groups of eight. Direct compares hidden, attention and FFN outputs. PCA uses
the same frozen teacher centering and projection for both sides. Channels
adds D46 diagonal permutation indices applied to both teacher-basis
projections. These are reused groupings originally fitted in student
coordinates. All comparisons use corresponding blocks with full gradients.
The geometry coefficient is fixed to half the ratio of mean top-16 to
geometry gradient norms on the audit sample, capped at 10. Actual rollout
gradient shares may differ.

Inspect `runs/night-d48-*/summary.json` and the per-job logs alongside it.
Negative paired differences favor the run. SE measures window variation.
Best step includes step zero and is descriptive. Only final weights are
saved. A failed training process is logged and the queue proceeds while
there is enough disk space.

### Archive D48 separately on rigga

From the repository root with HF write access to RockTheBoat, run

```bash
ROOT=/media/nvme_2tb/maked/olmicro_oprd
HF_XET_CACHE="$ROOT/hf/xet" "$ROOT/.venv/bin/python" olmicro/archive_d48.py --publish-and-clean
```

This publishes the five step 200 exports from night-d48-20261230-024543
to public RockTheBoat repositories. All five pinned revisions must verify
before local weight files and completion markers are removed. Logs, reports,
assets and hf_verified.json receipts remain. Rerun the same command after
an interrupted upload.

### D49 — AI2 DataDecide 300M, Dolma 1.7, seed-default

Use the existing rigga environment. Run preparation and training separately
from the repository root.

```bash
bash olmicro/run.sh d49-prepare
bash olmicro/run.sh d49
```

Preparation verifies pinned SHA256 hashes from the
[student](https://huggingface.co/allenai/DataDecide-dolma1_7-300M/tree/step42500-seed-default)
and [teacher](https://huggingface.co/allenai/DataDecide-dolma1_7-300M/tree/step45787-seed-default).
At 320 × 2048 tokens per update these represent 27,852,800,000 and
30,006,968,320 tokens. The model uses 16 sequential pre-RMSNorm blocks,
16 Q/K/V heads, RoPE and SwiGLU. The converter splits fused QKV and
up/gate tensors into native Transformers Llama layout and stores BF16
weights. Only temporary downloaded FP32 copies are discarded. No remote
model code runs. Use the included tokenizer.json with special tokens
disabled and EOS 50279. The model has 50304 logits and 50280 token IDs.

The separate datadecide-300m directory under OL_ROOT contains the pair,
retokenized WikiText and the Dolma 3 mixture with D48 quotas. A fresh
tokenization changes text boundaries. Compare paired changes within each
experiment. Absolute token NLL across tokenizers is not directly comparable.
Reserve about 14–15 GiB before preparation. The queue checks for 10 GiB
free after preparation. Keep the existing Olmicro files untouched.

D49 fits new Link projections on 4096 training prompts, repeats the D48
audit and merge baseline, then runs the five 200-step jobs in D48 order.
See datadecide-300m/runs/night-d49-*/summary.json and each job's log.
The optional tracking project is datadecide-oprd. No time limit or uploads
of checkpoint weights. D49 changes architecture, training corpus, model
size, token budget and tokenizer, so it cannot isolate an MHA effect.


The earlier 530M pair (44.73B and 50.46B tokens) remains available via
`d49-530m-prepare` and `d49-530m` in its own datadecide-530m directory.

If a D49 audit fails after successful calibration, reuse that calibration
in a fresh queue with
`bash olmicro/run.sh d49 --reuse-calibration /absolute/path/to/night-d49-RUN/calibration`.
The audit and all training jobs run from the start. The earlier logs remain intact.

### D50-A — DataDecide 300M Channels with head and final norm supervision

Run `bash olmicro/run.sh d50-a` on rigga. An optional absolute D49 directory
overrides night-d49-20261230-142029. Keep the calibration directory referenced
by its audit. The launcher starts from the original 27.85B student and checks
the adapter hash, pair, training data, initial prompt order and Dolma holdout.

All student parameters train. The frozen teacher supplies Channels targets
at all 16 blocks, a target for final RMSNorm outputs on response positions
and a cosine similarity matrix for sampled LM head rows. Loss equals
Channels + final norm distance + 50 × head relation MSE. Student top-16
indices select active head rows. There is no KL, CE or embedding relation loss.
D49 control included both head and embedding relations alongside top-16 KL.

Use 1000 updates at batch 64 and seed 221. LR rises linearly from 1e-6
at step 1 to 2e-5 at step 20 and stays there. Use a 128-token prefix and
up to 256 generated tokens. Score Dolma and WikiText at steps 0, 1, 5 and
every 20 updates. D49 used a different LR and warmup, so a comparison at step 200
combines objective and schedule changes.
Keep one rolling export every 50 updates and the final step_01000.
Exports contain model weights and inference assets only.

### D51 — wider DataDecide 300M checkpoint gaps

Run `bash olmicro/run.sh d51` in the same rigga environment. Keep the
D49 datadecide-300m directory available. Each pair gets a separate root,
a newly converted student, fresh calibration, audit and 50/50 weight merge
baseline. The teacher and evaluation data are shared by symlink. Allow
6 GiB free before preparing each pair. The queue retains the last rolling
export (150), the final export (200) and logs under each root.

The teacher stays at step 45787. Doubling the distance from step 42500
targets 39213. The nearest published seed-default checkpoint is
[38750](https://huggingface.co/allenai/DataDecide-dolma1_7-300M/tree/step38750-seed-default).
Doubling that actual distance targets 31713, closest to
[31250](https://huggingface.co/allenai/DataDecide-dolma1_7-300M/tree/step31250-seed-default).
The second job runs only if the step 200 Dolma NLL improves over its own
starting student by more than two paired standard errors across 512 windows.
This is a screening rule for a single training seed.

Each job repeats the first 200 steps of the D50-A recipe with seed 221.
Channels compares corresponding blocks. It projects both sides into the
teacher PCA basis and compares direction, log norm and local directions
in four groupings of 32 groups of eight dimensions. Procrustes informs
the groupings during calibration. Training uses no cross-layer transport
or explicit rotation of the student vectors. The final RMSNorm and head
losses remain active. Compare each job with D50-A at step 200 (30.03%
of the Dolma gap closed). Each summary is in
`datadecide-300m-*/runs/night-d51-*/summary.json`.

### D50-Link — full OPRD-Link v0.2 on the D50-A starting pair

Run `bash olmicro/run.sh d50-link` for one 200-update job. It uses the
same D49 audit and adapter as D50-A and starts from the original 27.853B
student. It does not launch D51. Keep both the audit and its calibration
directory. The launcher checks the model pair, adapter hash, prompts and
held-out windows. Batch 64, seed 221, LR 2e-5 with 20 warmup updates,
eval every 20, rolling every 50 and final export at step 200.

The D45/D46 objective compares hidden states (8), attention outputs (6)
and local FFN outputs (25) using separate PCA bases, teacher-to-student
Procrustes alignment, scale, channel permutations and Sinkhorn transport.
It adds top-16 reverse KL and embedding and head relations (50 each).
D50-A supervised the final norm directly. Here KL supplies its gradient.
Compare against D50-A at step 200 as a full recipe change. The comparison
cannot isolate the effect of rotations.

### D50-White — DataDecide adaptations of Link v0.3 and v0.4

Run `bash olmicro/run.sh d50-white` for two independent 200-update jobs
(v0.3 then v0.4). Individual commands are `d50-v03` and `d50-v04`.
Both start at step 42500 with the original D50 teacher, train all student
parameters and use D50-A's LR, warmup, prompts, metrics and export policy.
When D50-A logs are available, vs_d50_a.json reports paired Dolma NLL
differences at step 200. Negative values favor the new run.

Calibration uses 256 on-policy responses for means and whitening, then 32
separate responses for 128 shared token anchors. Fit separate full-width
transforms with ridge 0.1 and token offsets for up to 1024 frequent IDs.
Equal depths give one-to-one block boundaries. Calibration restores the
training RNG state. Both runs use unit weight for the block geometry and
final RMSNorm distance, plus 50 times head relation MSE.

* v0.3 uses White Conditional MSE and detaches inputs after block one.
* v0.4 uses global backpropagation and Corr + 0.1 Var + 0.1 Cov, computed
  over valid response tokens per rank and weighted by their count.

These compare geometry recipes on a base model. The original Poziomka
v0.3 froze the final norm and head. Its v0.4 pilot used PowerOPD and SFT
replay. Here both use the same D50-A output supervision without KL or CE.

### D50 geometry ablations

Run `bash olmicro/run.sh d50-geometry` for three independent 200-update jobs
on the D50 pair. The individual modes are `d50-v04-var`, `d50-v04-cov`
and `d50-v05`. Each uses the D50-White calibration procedure, global
backpropagation, final norm and head terms. Only the block loss changes.

* Var matches anchor standard deviations, normalized by teacher trace.
* Cov compares covariance matrices normalized by their respective traces.
* v0.5 starts with Var. After 50 complete steps, the preceding 50 global
  token-weighted Var values determine the next Cov fraction. It rises
  linearly from zero at 90% of the first 20 steps’ mean to 0.75 at 70%
  and can decrease again.

The DataDecide adaptation balances gradient norms at each block's anchor
projection across ranks. For fraction f, Var receives weight (1-f) and
Cov receives f times the detached Var/Cov gradient norm ratio. If either
norm is zero, use Var alone for that block. Poziomka balanced parameter
gradients alongside replay SFT. The DataDecide jobs have no SFT replay.
The logged secondary_target is the requested projection gradient fraction,
cov_weight is the mean coefficient, and var_mean includes the current
step. Check cov_activation.json for the first active step and active count.
Zero active steps means v0.5 used the Var objective throughout.


### D50 output and adaptive geometry comparison

Run `olmicro/archive_d50.py --publish-and-clean` using the Olmicro Python
environment to publish the previous D49 and D50 final exports to public
RockTheBoat repositories. All selected files are verified at pinned revisions
before removing local final weights and discarding the corresponding rolling
checkpoints without uploading them. Reruns verify existing HF receipts.
Logs, calibration, the original student and the teacher remain local.

Run `bash olmicro/run.sh d50-ablation` for three fresh 200-step runs in order.

* `d50-output` uses final RMSNorm distance and 50 times head relation MSE.
  Block geometry is logged for comparison with zero weight.
* `d50-v05` adds adaptive Var and Cov with unit geometry weight.
* `d50-v05-balanced` rescales that geometry term by the detached ratio
  of final to geometry gradient norms on all decoder block parameters.
  Zero norms fall back to unit weight.

Both v0.5 runs measure the two gradients separately across ranks before
clipping. The logged grad_share_geometry uses the weighted geometry norm
divided by the sum of both norms. grad_cosine measures their alignment.
The balance calculation excludes embeddings, final norm parameters and
head parameters. All remain trainable. This adds two backward traversals
and two FP32 gradient reductions per step.

### D51 Channels ablations on the D50-A pair

Run `bash olmicro/run.sh d51-ablation` for eight independent 50-step runs
on eight GPUs. Individual commands range from `d51-a` through `d51-h`.
The original `d51` command still runs the checkpoint distance experiment.

All variants reuse the D49 calibration and the first 3200 training prompts.
They retain final norm supervision and 50 times head relation MSE, with
all student parameters trainable. LR peaks at 2e-5 after 20 warmup steps.
Only the final weights are saved. Allow about 6 GiB for eight exports.

* A, B and C use one Channels signal each, respectively hidden, attention and FFN.
* D applies Channels to the residual change across each block.
* E keeps global cosine and log norm distance on all three original signals.
* F keeps only grouped cosine on those signals.
* G uses separate PCA bases and maps teacher vectors into student coordinates
  with the transpose of the fitted orthogonal map. No edge scale is applied.
* H replaces fitted permutations with four fixed random permutations per
  signal and layer using a private generator seeded with 221.

The queue writes summary.json after each run. It compares paired Dolma windows
against D50-A at the common evaluation step 40, and against the original
student and other ablations at step 50. Lower NLL is better.

### D52 hidden-state ablations

Run `bash olmicro/run.sh d52` for five independent 50-step runs. Commands
`d52-a` through `d52-e` select individual runs. The queue reads the D51-A
reference from ablation-d51-20261230-223523/summary.json and compares
paired Dolma NLL at step 50. It uses D51 training settings, all hidden
block outputs, final norm and head supervision. Only final weights are saved.

| Run | Coordinates | Groups | Block loss |
|---|---|---|---|
| A | Native | Contiguous | Local cosine |
| B | Native | Four random permutations | Local cosine |
| C | Native | Same as B | Global cosine + local cosine + log norm |
| D | Teacher PCA | Four random permutations | Global cosine + local cosine + log norm |
| E | Teacher PCA | Calibrated | Local cosine |

Native controls require equal, aligned widths. All variants reuse the D49
experiment artifacts for input checks. A through C bypass projection.
A versus B changes grouping and the number of views. C versus D changes
centering, basis and retained width. Compare D and E separately to D51-A
to isolate grouping and removal of the global terms respectively.

### D53 teacher centering and projection width

Before training, use the Olmicro environment to run
`python olmicro/archive_d52.py --publish-and-clean`. It selects the D50
output and adaptive runs plus the D51 and D52 ablation summaries. Only
final exports go to public HF repositories. After verification the script
removes their local weights and associated rolling exports. Keep calibration,
metrics and window logs for the D53 comparisons.

Run `bash olmicro/run.sh d53` for four independent 50-step runs (A/B/C/E). All use
the D52-D hidden global, local and norm terms plus final norm and head.
The queue reports paired Dolma differences against D52-D at step 50.

| Run | Center on teacher | Coordinates |
|---|---|---|
| A | yes | Original 1024 |
| B | no | Original teacher PCA 256 |
| C | yes | Seeded random orthonormal columns 256 |
| D (optional, via `d53-d`) | yes | Extended teacher PCA 512 |
| E | yes | Extended teacher PCA 1024 |

The first wide job regenerates calibration continuations using the D49
prompts with isolated RNG. It estimates teacher covariance on the fit split,
keeps the original 256 columns and diagonalizes covariance in the remaining
orthogonal subspace. This is a nested extension using fresh samples.
Both wide runs share one cached basis and log its digest. Four random
groupings per block use the D52 seed. Group indices match at equal width.

### D54 — OPRD-Link v0.6 on DataDecide 300M

Run `bash olmicro/run.sh d54-diagonal` from the repository root on rigga with the
original D49 audit, PCA calibration, prompt list and data. Allow at least
4 GiB free. The first run tests diagonal layer pairing for 50 updates.
It exits after the pilot. The aliases `d54` and `v06` also run only the pilot.
Launch `bash olmicro/run.sh d54-long` separately. It starts from the original
student and reuses anchors from the latest completed pilot. Pass
`--anchor-source /path/to/pilot` to select a specific run. Its only objective change is the layer map. Each student block
matches up to three teacher blocks by U-CKA with a relative depth penalty
of 0.25 and softmax temperature 0.05. See `mapping.json` for weights,
teacher coverage and anchor participation ratios.

Use 1,024 paired response positions from 128 rollouts and estimate U-CKA
on 512 positions from 64 other rollouts. Each side uses its own fixed
centered D49 PCA (256 dimensions per block). For every valid response
token at every block, compare cosine similarities to the paired anchors
globally and in four fixed random partitions of eight anchors per group.
Add squared log relative norm error with weight 0.1. Average losses over
edges by map weight and equally over blocks. Use full-width centered
anchor profiles at final norm with global and radial terms, plus sampled
head row relation MSE with weight 50. All student weights train. The
relational loss supports different depths and widths. This launcher tests
a single shared-tokenizer pair.

Both runs use batch 64, seed 221, 128 prompt and up to 256 generated
tokens, 20 warmup steps and peak LR 2e-5. Reshuffle training windows
after each pass while excluding the same Dolma validation windows.
The long loop budgets eight hours including evaluations and saves, with
a one-minute reserve for shutdown and a 10,000-step ceiling. Startup
and the pilot are extra. Evaluate at steps 1, 5, then every 10 (pilot)
or 50 (long) and at completion. Record the first evaluation reaching
80% of the student-to-teacher Dolma NLL gap and continue training.
The long run keeps `best/latest`, `rolling/latest` every 100 updates
and the final export. Read `summary.json` and `comparison.json` for
best and final results and paired differences at step 50.

### D54-B and D54-C — diagonal ablations

Run `bash olmicro/run.sh d54-bc` to launch B then C and exit. Each uses
50 steps from the original student and the latest completed D54-A anchor
bank. Supply `--anchor-source /path/to/pilot` to pin a pilot. Individual
commands `d54-b` and `d54-c` run one variant each. Long training remains
a separate command.

| Run | Block loss | Final RMSNorm loss |
| --- | --- | --- |
| D52-D | Teacher PCA with random groups | Direct |
| D54-A | Anchor profiles | Anchor profiles |
| D54-B | Anchor profiles | Direct |
| D54-C | Teacher PCA with random groups | Anchor profiles |

The combined command writes `comparison.json` in C's run directory.
Positive paired Dolma differences indicate higher NLL. A minus B and C
minus D52-D measure the effect of using anchor profiles at final RMSNorm.
A minus C and B minus D52-D measure their effect in the blocks.
The interaction is (A − B) − (C − D52-D). D52-D comparisons require
the historical D52 summary and per-window logs.

### D55-C — gradient-ranked teacher PCA

Run `bash olmicro/run.sh d55-c` for one 50-step ablation. It reads
D54-C (20261231-025555) and its original diagonal anchor source, then
starts from the same student. It exits after writing the paired step-50
Dolma differences and WikiText scores to `comparison.json`.

Extend the teacher PCA to 1024 directions with the D53 cache. In each
block project gradients of summed teacher next-token NLL into this basis.
Average absolute projected gradients across the 256 continuation targets
in each of the first 128 training windows, using actual Dolma tokens.
Select the top 256 directions once, preserving PCA order within the subset.
See `ranking.json` for scores, selected axes and overlap with D54-C.
Training uses D54-C on-policy rollouts, random groups, relational final
norm and head loss. The gradient ranking is inspired by Flex-KD. The
shared PCA projection still requires equal hidden widths.

### D55-C long run

Run `bash olmicro/run.sh d55-long` separately. It starts at the original
student with the D55-C pilot's fixed anchors and direction ranking
(20261231-030710). Keep the D53 PCA cache matching the pilot checksum.
The training loop uses the D54 long budget and retention policy, with
diagonal pairing and D55-C loss. Check the step-50 Dolma NLL against
the pilot's 2.35487551. The 80% target is 2.35161950.

### D56-A — full PCA coverage

Run `bash olmicro/run.sh d56-a` for 200 updates from the original DataDecide
300M student. Use all 1024 centered teacher PCA directions in both models
and four random partitions into groups of eight. Reuse D55-C's diagonal
map, fixed final RMSNorm anchors, head loss, batch 64 and LR 2e-5.
The full basis makes gradient selection redundant. The change in group
membership also affects the local cosine term. Save rolling at 100 and
final at 200. The launcher compares matching steps to the D55-C long run
(035712) in comparison.json with paired Dolma differences and WikiText NLL.

### D56-B and D56-C — output coupling and anchor refresh

Run `bash olmicro/run.sh d56-bc` for B followed by C, or use `d56-b`
and `d56-c` separately. Allow 6 GiB free for the pair. Both start from
the original student and reuse the D55-C pilot's 256 selected PCA axes,
group seed, and diagonal pairing. Each ends at step 200 and compares
matched Dolma windows and WikiText NLL with D55-C long in comparison.json.

B adds 0.1 times cross_relative_mse. For each valid response prediction
use the preceding final normalized state and the sampled head rows
(1024 random vocabulary anchors plus up to 2048 active candidates).
Center each vector of sampled logits across the sample. Divide its MSE
against the teacher by the teacher's centered mean square, floored at
1e-6. Backpropagate through both student states and head rows.

C keeps the original loss. Replay the pilot's calibration draw once and
verify the two final banks before saving contexts.pt. After updates 50,
100 and 150, recompute only the student's final bank, center and scale
on these fixed positions and broadcast from rank zero. Compare
final_norm_distance with original_final_distance on the same tokens.
The teacher and PCA stay fixed. A replay mismatch stops C before training.

### D57 — sampled logit control and hidden Channels

Run `bash olmicro/run.sh d57-b` for the cross-only control. Then run
`bash olmicro/run.sh d57-channels` for the D52-D hidden addition.
Alternatively `bash olmicro/run.sh d57` launches both in order.
Allow 2 GiB free per run or 4 GiB for the pair. Both start from the
original DataDecide 300M student with batch 64, LR 2e-5, seed 221,
rolling export at 100 and final at 200. Keep D49 calibration and
D56-B (170128) metadata and window logs.

Both use 0.1 times D56-B cross_relative_mse with no separate final
norm or head loss. The second adds unit-weight D52-D hidden geometry
on all blocks with 256 leading teacher PCA axes, global cosine, four
random partitions into groups of eight and the relative norm term.
Shared PCA requires equal widths. Prompt IDs match across runs while
student continuations can diverge. comparison.json reports signed NLL
differences versus D56-B and, for Channels, versus the cross-only run.
Paired SE measures variation over evaluation windows within these runs.

### Archive D53–D57

Run `python olmicro/archive_d57.py` to preview completed DataDecide 300M
exports and estimated space savings. Add `--publish-and-clean` to publish
the final exports to public RockTheBoat repositories. After verifying
all selected revisions and weight hashes, the script removes those local
weights and their older rolling checkpoints. Rolling files stay off HF.
It preserves best checkpoints, calibration, logs and receipts. The timed
D55-long run ending at step 5265 is selected explicitly. Unfinished runs
are skipped. Run again after D57-Channels finishes if needed.

### D58 — long D57-Channels run

After the separate D53–D57 archive, run `bash olmicro/run.sh d58` with
at least 4 GiB free. Start from the original DataDecide 300M student.
Keep D57-Channels losses, seed and batch. Warm up for 20 steps to 5e-6,
then keep LR constant through step 5000 without a time limit. The 320,000
prompts reuse shuffled training windows after exhausting the first pass,
always excluding the Dolma holdout. Evaluate at 0, 1, 5 and every 50 steps.
Keep one rolling export every 100 steps and the final step_05000.

### D59 — earlier 300M student

Run `bash olmicro/run.sh d59` from the repository root with eight GPUs
and 6 GiB free. This prepares step38750-seed-default in a separate
`datadecide-300m-38750` directory and shares the original D49 teacher
(step45787-seed-default), WikiText and Dolma data. It fits fresh calibration
on 4096 prompts, evaluates student, teacher and 50/50 weight merge on the
same 512 reserved windows, then trains D58's hidden PCA Channels + 0.1
sampled logit loss for 1000 updates at 5e-6 (20 warmup, batch 64, seed 221).
Both sides use the teacher's 256 PCA axes at the same block index.
The run requires matching hidden widths and depth.

Under `runs/night-d59-*/`, follow `channels.log` during training and
read `summary.json` for paired Dolma comparisons. WikiText and Dolma
are evaluated at 0, 1, 5 and every 50 steps. One rolling export is kept
every 100 steps and the final export is `channels/step_01000`.

### D60 — DataDecide 300M at 20.48B → 30.01B tokens

Run `bash olmicro/run.sh d60` on eight GPUs with 6 GiB free. This uses
step31250-seed-default and the same step45787 teacher as D59. It recalibrates
on 4096 prompts and repeats the student, teacher and 50/50 merge audit.
Train from the original earlier student for 3000 updates at 5e-6 with the
D59 loss and schedule. The batch of 64 uses 192,000 distinct training
window IDs across the run, excluding the 512 Dolma evaluation windows.
Under `datadecide-300m-31250/runs/night-d60-*/`, follow `channels.log`
and check `summary.json`. Exports include one rolling model every 100
steps and the final `channels/step_03000`. These omit optimizer and RNG state.

### D61 — read-only D60 audit

Run `bash olmicro/run.sh d61-audit` on eight GPUs. The latest D60 run
with channels/args.json is selected. Pass `--run /path/to/night-d60-...`
to select a particular run. The audit compares the initial student to
the latest completed export, including rolling saves. Nothing is trained.
Live console output is mirrored to a sibling log. Each snapshot is saved
to the audit directory in report.json.

The first 64 reserved windows provide real tokens for representation
measurements. Each rank fits an orthogonal rotation on four windows in
teacher PCA coordinates and checks it on four different windows.
U-CKA matrices (student rows, teacher columns), RMS ratios, retained
variance and cosine scores are averaged across the eight ranks.
Three more batches of 64 held-out prompts are shared between snapshots.
Channels and 0.1 × Cross use fresh on-policy continuations. CE uses
the original Dolma continuations. These are diagnostic gradients.
The audit averages gradients across ranks before computing dot products,
then averages Gram matrices over batches. Norms are RMS norms across
batches. Share is the Channels norm divided by the sum of both component
norms. Undefined cosines are null. No optimizer or clipping is applied.

### D62 — gradient selection on the D60 pair

Run `bash olmicro/run.sh d62` on eight GPUs. The run starts from the
original 300M step31250 student and uses the D60 calibration and prompt
order from `night-d60-20270101-134525`. The first 128 training windows
supply real next-token targets for scoring each block's 1024 PCA axes by
mean absolute projected teacher NLL gradient. Keep 256 axes per block,
in PCA order, fixed for all 200 steps. This adapts the feature selection
idea from Flex-KD. The D60 Channels objective, random grouping, Cross
weight of 0.1, LR 5e-6, batch 64 and seed 221 stay fixed.

Check ranking.json for overlap with the original 256 directions. Logs
include paired Dolma NLL differences and SE, and WikiText NLL differences
against D60 at 0, 1, 5 and every 50 steps. Negative differences favor D62.
Rolling weights at 100 and final weights at 200 go under flex-d62-*.

### D63-A — dynamic Cross weight

Run `bash olmicro/run.sh d63-a` for 200 steps on eight GPUs. This repeats
D60 with its original variance-ranked PCA axes, student, calibration,
prompt order and evaluation windows. D62's feature ranking is disabled.
The trainer separately sums Channels and raw Cross gradients across GPUs
and normalizes both by the global response token count. All trainable
student parameters contribute, including the final norm and LM head.

Each step uses `cross_weight = min(100, channels_grad_norm / cross_grad_norm)`.
The cap limits amplification of a small Cross gradient. Check `cross_capped`,
`grad_cosine` and `grad_share_cross` live. The target 0.5 means equal
component norms before summation, clipping and AdamW. Negative cosine
indicates opposing gradients even at equal norms. Evaluate Dolma and
WikiText against D60 at matched steps. The changing weight makes total
loss hard to compare across steps. Rolling and final checkpoints are
under `balanced-d63-a-*`.

### D63-B, C and D

Run `bash olmicro/run.sh d63-bcd` to run the three independent 200-step
trials sequentially with live logs. Each starts from the original D60
student and reports matched D60 comparisons. Individual modes are
`d63-b`, `d63-c` and `d63-d`.

* B uses only raw Cross with unit weight. It skips Channels differentiation.
* C targets 80% Cross by gradient norm, subject to the same cap as A.
* D starts with A's weighting. For negative global gradient dot products,
  subtract the projection of Channels onto Cross before adding weighted
  Cross. This asymmetric PCGrad variant preserves Cross. In D,
  `grad_cosine` is measured before projection, `grad_share_cross` after.
  The reported scalar loss describes the unprojected objective.

## Wyniki i wnioski: D40–D71

Poniższy zapis pochodzi z wyników i logów przekazanych w trakcie eksperymentów;
nie wszystkie raporty z riggi są dostępne lokalnie. Podane SE to sparowany
błąd standardowy różnic NLL między oknami ewaluacyjnymi, jeśli zaznaczono.
Nie jest to niepewność między seedami. Wybrane minimum wielu ewaluacji
może być optymistyczne. NLL niżej oznacza lepiej; zamknięta luka na Dolma to
`100 × (NLL_student − NLL_model) / (NLL_student − NLL_teacher)` dla danej
pary i zestawu okien. Nie porównywać bezpośrednio procentów między parami.
WikiText i Dolma są osobnymi pomiarami; ich względne wyniki mogą się różnić.

### Olmicro: D40–D48

Na wspólnej ewaluacji Dolma dla pary Olmicro 810M: teacher miał NLL 2.19967,
a student 2.50905. D40 z Flex-KD zakończył na 3.65124; D41, kontrola z
reverse KL, na 2.47960. D43 z delta U-CKA i reverse KL osiągnął 2.48063;
D43 minus D41 wyniosło +0.001035 ± 0.000160 SE. W audycie gradientów D43
ważona delta miała około 8.85% sumy norm komponentów na początku i 13.97%
przy step 500; jej cosinus z gradientem KL wynosił odpowiednio +0.0203 i
−0.0439. To pomiar gradientów, nie udział w aktualizacji AdamW.

D44 (delta alpha 10) osiągnął 2.54520, czyli +0.06560 ± 0.00158 SE
względem D41. D45, pełny Link v0.2, osiągnął 2.59026; D45 minus D41
+0.11066 ± 0.00651 SE. Spadek straty geometrycznej nie zagwarantował
poprawy NLL.

D46 użył bliższych checkpointów Olmicro 950B i 1T. Na wspólnej Dolma
student miał NLL 2.20696, teacher 2.19967, a merge 50/50 2.17167 —
lepiej niż oba. D47 pokazał m.in. minima CE w pobliżu interpolacji wag,
ale nie dowiódł, że to samo zjawisko wystąpi dla innych modeli. W D48
przy step 200 student startował z 2.20696, a końcowe NLL wynosiły: delta
2.21629, direct 2.21732, PCA 2.21375, channels 2.21309 oraz control
2.21656. PCA i channels były lepsze od control, ale wszystkie pogorszyły
wynik względem studenta i merge. Nie należy traktować 50-krokowej ablacji
jako dowodu stabilności dłuższego treningu.

### DataDecide: D49–D57

D49 zmienił jednocześnie model, architekturę, tokenizer i dane względem
Olmicro; nie izoluje więc samego MHA. Dla pary step42500 → step45787
na wspólnym Dolma student miał NLL 2.360672, teacher 2.349356, a merge
50/50 2.352805. Na step 200 delta osiągnęła 2.357150, direct 2.356883,
PCA 2.356097, channels 2.355766 i control 2.357912. Dla channels minus
control różnica wyniosła −0.002146 ± 0.000248 SE. Wszystkie nadal ustępowały
merge. W tej konfiguracji Channels wykorzystuje PCA teachera i porównuje
projekcje obu modeli w tych samych współrzędnych; nie jest to pełny obrót
Procrustesa wektorów studenta podczas straty.

D50-A z channels oraz nadzorem final norm i head osiągnął minimum Dolma
2.354293 na step 840 (56.37% luki), a na końcowym step 1000 2.355932
(41.89%). Zapisywano rolling i final, więc minimum z logu nie musi być
dostępnym checkpointem. Pełny Link v0.2 na tym samym punkcie startowym
pogorszył NLL do 2.384873 na step 200. Biegi różniły się receptą, dlatego
porównanie nie izoluje samej rotacji.

W ablacji D51 na step 50 hidden osiągnął 2.357271, random 2.357846,
local 2.357911, delta 2.358283, FFN 2.358588, global 2.358627,
Procrustes 2.360031 i attention 2.360072. D52: PCA z losowymi grupami
2.356980, PCA-local 2.357720, a trzy warianty w native coordinates
2.359747–2.360197. D53 na step 50: ortogonalny 2.357721, szeroki PCA
1024 2.357888, centrowany 2.358161, bez centrowania 2.359205; wszystkie
były gorsze od D52 PCA-random 2.356980. To krótkie testy: nie dowodzą,
że węższa projekcja ma wyższy sufit po dłuższym treningu.

D50-White v0.3 zakończył na 2.363110, v0.4 corr na 2.360491,
v0.4 var na 2.360092, a v0.4 cov na 2.359901. Dodatkowe próby na step
200 dały: output-only 2.359490, v0.5 2.359978 i v0.5-balanced 2.360596.
Różnice sparowane wynosiły v0.5 minus output +0.000488 ± 0.000102 SE oraz
v0.5-balanced minus output +0.001105 ± 0.000135 SE. Zmniejszanie metryk
var/cov nie przełożyło się tutaj na lepszy wynik Dolma.

D54-A na step 50 osiągnął 2.358989; D54-C 2.355607. D55-C z rankingiem
256 kierunków PCA według gradientu teachera osiągnął 2.354876; różnica
D55-C minus D54-C wyniosła −0.000731 ± 0.000153 SE. To inspiracja Flex-KD,
nie reprodukcja całego oryginalnego algorytmu. Długi D55-C osiągnął minimum
2.354574 przy step 100, po czym pogarszał się do 2.439091 na step 5265.
Ustalony cel 80% luki nie został osiągnięty. Krótkie wyniki D54/D55 były
więc mylące jako wskaźnik długiej stabilności.

D56-A z 1024 kierunkami osiągnął na step 200 2.355614; D56-B z dodatkowym
sampled Cross 2.352725 (70.23% luki), a D56-C z odświeżaniem anchorów
2.354642. D57 cross-only osiągnął 2.356527 na step 200; D57-Channels plus
Cross 2.353863, różnica −0.002665 ± 0.000315 SE wobec cross-only. WikiText
D57-Channels wynosił 3.218761 wobec 3.219257 na starcie; nie pokazuje to
uniwersalnego braku degradacji poza tym zestawem.

### D58–D60: rosnąca odległość checkpointów

| Run / step | Student → teacher | NLL student | NLL teacher | NLL model | Luka zamknięta | Wiki delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| D58 / 400, najlepszy w dostępnych logach | 42500 → 45787 | 2.360672 | 2.349356 | 2.353316 | 65.01% | −0.000460 |
| D58 / 650 | jw. | 2.360672 | 2.349356 | 2.353547 | 62.97% | −0.000634 |
| D59 / 850, ostatnia ewaluacja przed awarią | 38750 → 45787 | 2.368634 | 2.349356 | 2.360554 | 41.92% | −0.000051 |
| D60 / 450 | 31250 → 45787 | 2.422875 | 2.349356 | 2.458552 | −48.53% | +0.041456 |

D58 przerwano po step 682; różnica step 650 minus 400 wynosiła
+0.000231 ± 0.000112 SE na tych samych oknach. D59 przerwano około step 871;
step 850 minus student wynosił −0.008080 ± 0.001000 SE, a minus merge
+0.008211 ± 0.001006 SE. D60 przerwano około step 550; merge startowych
wag miał NLL 2.370397, 71.38% luki. D59 i D60 miały tę samą receptę,
ale osobne kalibracje i różne pary; tokenowa odległość checkpointów
wzrosła mniej więcej 2×, natomiast początkowa luka NLL wzrosła około 3.8×.

### D61–D65: audyty i balans gradientów

D61 porównał oryginalnego studenta D60 i rolling step 500 na czterech
batchach audytowych. Na początku normy globalnych gradientów Channels,
ważonego Cross i diagnostycznego CE wynosiły 0.32078, 0.006735 i 0.5936;
cosinus Channels–Cross −0.166 i całego gradientu względem CE +0.279.
Na step 500: odpowiednio 0.06509, 0.01013 i 0.8127; cosinusy −0.438
oraz −0.123. CE służył tylko jako diagnostyka, nie jako składnik treningu.
Wynik wskazuje na konflikt w badanych batchach, ale nie dowodzi jego
przyczyn ani tego, że średni gradient wyjaśnia każdy krok AdamW.

D62 zastosował wybór kierunków PCA inspirowany Flex-KD, przy stałej wadze
Cross 0.1. Na step 200 Dolma wyniosła 2.450505, o +0.000610 ± 0.000497 SE
względem D60 na tym samym kroku; Wiki pogorszyła się o 0.003796 względem
D60. Nie wykazano poprawy. To nie była pełna reprodukcja Flex-KD.

D63, step 200: A z dynamicznym bilansem 50% normy Cross osiągnął 2.423551;
B cross-only 2.438738; C z celem 80% Cross 2.434783; D z projekcją
konfliktującego gradientu 2.425854. Start wynosił 2.422875. A względem D60
był lepszy o 0.026344 ± 0.001609 SE, ale nie poprawił wyraźnie studenta.
Końcowy cosinus Channels–Cross w A wynosił −0.560. Udział 50% opisuje
stosunek norm komponentów przed sumowaniem, clippingiem i AdamW, nie 50%
wpływu na wynik czy parametrów po aktualizacji.

D64/D65 na held-out kontekstach znalazły zgodność warstw po przekątnej:
średnie liniowe CKA 0.984130 dla oryginalnego studenta, 0.981924 dla D60 step
500 i 0.984617 dla D63-A step 200. Średnia korelacja matched features na
check split wyniosła odpowiednio 0.5115, 0.5007 i 0.5191. Wysokie CKA
nie dowodzi zgodności pojedynczych współrzędnych ani tego, że poprawa
geometrii musi poprawić NLL. Dopasowanie po przekątnej dotyczy tej pary,
nie jest założeniem dla różnych architektur.

### D66–D70: feature matching i nowe baseline’y

D66/D67 dopasowują PCA feature’y osobno dla studenta i teachera w każdej
warstwie: 64 okna fit, 32 check, do 256 wymiarów, przypisanie Hungarian
według bezwzględnej korelacji i dopasowanie znaków. D66 używa batch 64.
D67 ostatecznie użył batch 256: 32 rollouty/GPU, prefix 256, do 256
wygenerowanych tokenów oraz mikrobatch 4 w forward/backward. Dlatego nie
jest jednoczynnikową ablacją D63. D66 użytkownik oceniał w trakcie jako
nieobiecujący; końcowe liczby nie zostały tu przekazane.

D67 na step 200 miał Dolma 2.444532 (+0.021657 ± 0.001742 SE względem
studenta), Wiki 3.339954 (+0.007273) oraz `grad_cosine = −0.6631`.
Różnica wobec D60 na tym kroku to −0.005363 ± 0.003400 SE; różnice w
ustawieniach uniemożliwiają przypisanie jej samemu feature matchingowi.
Szacowane MFU 7.60% używa 86 TFLOP/s na GPU jako umownego mianownika;
to oszacowanie, nie licznik sprzętowy. Peak na raportowanej karcie 11.84 GiB.

D68 to raw OPRD-Vanilla: on-policy MSE residual outputs wszystkich bloków
na odpowiedzi, bez Link, Cross i normalizacji. Użytkownik zgłosił bardzo
zły wynik; dokładne metryki nie zostały przekazane. Czysta strata nie daje
bezpośredniego gradientu osobnej końcowej normie ani LM head.

D69 to SimOPD: średnia z unormowanych stanów tokenów odpowiedzi po końcowej
normie, podobieństwa do sparowanego FIFO do 2048 odpowiedzi, teacher→student
KL i temperatura 0.1. Na step 200 Dolma 2.429497 (+0.006622 ± 0.000302 SE),
Wiki 3.336613 (+0.003932), zamknięta luka −9.01%. To sygnał relacyjny na
poziomie odpowiedzi i końcowej reprezentacji, nie gęsty nadzór każdej warstwy.
`response_tokens` i `targets` w D68/D69 mają znany problem skali między
średnią ranków i globalnym zliczaniem; nie używać ich jako globalnej liczby
wygenerowanych tokenów bez ponownego sprawdzenia.

D70-A i B są adaptacjami inspirowanymi [FDD](https://aclanthology.org/2025.acl-long.1125/),
nie reprodukcją pełnej metody z publikacji. A porównuje zmiany log-probabilities
między sąsiednimi stanami, B same stany, po projekcji przez własne final norm
oraz head każdego modelu. Wszystkie bloki, ważne tokeny odpowiedzi i stała
próbka 256 wspólnych tokenów słownika; centered Smooth L1 po normalizacji
RMS teachera. To restricted softmax, nie pełna dystrybucja. Brak końcowego
output KD; osobnych lossów A i B nie łączono. Użytkownik zgłosił brak
poprawy, lecz nie podał tabel wyników. Ograniczony słownik i logit lens we
wczesnych blokach wymagają ostrożnej interpretacji.

### D71: powtórzenie D59, 2000 kroków

D71 wraca do pary 38750 → 45787, używa recepty D59: hidden PCA Channels
plus 0.1 sampled Cross, LR 5e-6, batch 64, seed 221, eval co 50 i rolling
co 100 kroków. Polecenie `bash olmicro/run.sh d71` wykonuje nową kalibrację,
audyt i trening, wymaga ośmiu GPU i co najmniej 6 GiB wolnego przed
przygotowaniem. Output treningowy jest transmitowany do konsoli i logu.

Pierwszy bieg uległ awarii CUDA po step 989 na rank 2; brak w przekazanym
fragmencie wyników Dolma/Wiki, więc nie da się ocenić przebiegu jakości.
Po restarcie hosta dodano `bash olmicro/run.sh d71-resume`: znajduje ostatni
kompletny rolling, zachowuje go, używa tej samej kalibracji i kolejności
promptów, przechodzi do następnego batcha i zapisuje osobny run. Metryki
odnoszą się do oryginalnego studenta; numeracja kroków jest ciągła. Optimizer
i RNG startują od nowa, z 20-krokowym warm-upem LR; nie jest to bitowo
dokładna kontynuacja. Wznowienie używa siedmiu GPU (domyślnie 0,1,2,3,4,5,6 po przenumerowaniu),
batch 56 zamiast 64 i licznika już przetworzonych sekwencji do wyboru
kolejnego promptu. Docelowy step pozostaje 2000, lecz zmienia się łączna
liczba sekwencji. Wznowienie obsługuje także opcjonalne `--checkpoint`
z pełną ścieżką. Wynik wznowionego D71 nie został jeszcze przekazany.

D71 można przedłużyć od ukończonego `step_02000` o 8000 aktualizacji do
step 10000 poleceniem `bash olmicro/run.sh d71-extend`. Kontynuacja używa
siedmiu GPU, batch 56 i oryginalnej kalibracji, wydłuża deterministyczną
kolejność promptów i sprawdza istniejący prefiks. Optimizer i RNG zaczynają
od nowa, z warm-upem przez 20 kroków. Metryki i rolling co 100 kroków
zapisywane są w osobnym runie; ponowne `d71-extend` po awarii wybierze jego
najnowszy kompletny rolling lub final step 2000. Final to step 10000.
