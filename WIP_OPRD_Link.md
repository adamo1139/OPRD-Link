# OPRD-Link — gęsta destylacja geometrii reprezentacji między modelami językowymi o różnych architekturach

**Stan na 26 grudnia 2026 · [v0.3 White Conditional](#v03-white-conditional) · poniżej zachowano projekt v0.1 i plan v0.2**

## Streszczenie

Czy model o krótkim pretreningu może przejąć część kompetencji lepiej wytrenowanego nauczyciela przez odtworzenie geometrii jego obliczeń? Proponujemy OPRD-Link, metodę destylacji na odpowiedziach generowanych przez ucznia. Dwa niezależne plany transportu optymalnego wiążą wszystkie bloki obu modeli. Pierwszy opisuje stany strumienia rezydualnego, drugi zmiany tych stanów. Dla każdej pary bloków wyznaczamy układ współrzędnych za pomocą PCA i ortogonalnego dopasowania Procrustesa. Porównujemy całe wektory oraz grupy współrzędnych wybrane przez permutacje wyuczone na podstawie wag i aktywacji obu modeli, w tym stanów ukrytych i ich przyrostów. Zamrażamy cały adapter przed pierwszą aktualizacją ucznia.

Głównym kryterium sukcesu jest jakość samodzielnego ucznia po odzyskaniu zdolności generowania przy ustalonym budżecie GPU. Dopuszczamy przejściową regresję podczas destylacji geometrii. Przedstawiamy hipotezy i protokół ich sprawdzenia. Wyniki OPRD-Link pozostają do uzyskania.

## 1. Motywacja i pytanie badawcze

Pierwszy eksperyment dotyczy polskich modeli o wspólnym tokenizerze. Wielkości pretreningu są przybliżeniami podanymi przez zespół projektu.

| Cecha | Uczeń, [Poziomka Run15 (krok 5214)](https://huggingface.co/cpral/poziomka_instruct_eksperyment_bieg15_5214) | Nauczyciel, [Instruktor Lotnictwa 7B 2](https://huggingface.co/cpral/instruktor-lotnictwa-7B-2-hf) |
|---|---:|---:|
| Architektura | MoE | dense |
| Parametry ogółem | 4,12 mld | ok. 7 mld |
| Parametry aktywne na token | ok. 1,15 mld | ok. 7 mld |
| Bloki | 16 | 40 |
| Tokeny pretreningu | ok. 90 mld | ok. 8 bln |
| Rewizja HF | [`239a573`](https://huggingface.co/cpral/poziomka_instruct_eksperyment_bieg15_5214/tree/239a5731407319e01ac6ff66823b459341eef42e) | [`63e8487`](https://huggingface.co/cpral/instruktor-lotnictwa-7B-2-hf/tree/63e8487972cdbc3db3c68b228265acc278872d3d) |

Nauczyciel przetworzył około 89 razy tyle tokenów co uczeń. Różnice w pojemności, danych i architekturze utrudniają przypisanie jego przewagi samemu czasowi treningu. Chcemy sprawdzić, ile z tej przewagi można przenieść do istniejącej architektury ucznia. Po zakończeniu treningu zachowujemy format wag Poziomki. Inferencja nie wymaga adaptera ani nauczyciela.

### 1.1. Obserwacja poprzedzająca badanie

W naszym wcześniejszym eksperymencie OPRD-Bridge nadzorowaliśmy 15 z 16 bloków ucznia za pomocą 15 z 40 bloków nauczyciela przy randze 8. Po 250 krokach treningowy kosinus wzrósł z ok. 0,914 do 0,952.
Do oceny jakości odpowiedzi używamy benchmarku [Łodyga (MT-Bench PL)](https://github.com/adamo1139/lodyga). Obejmuje on 80 dwuturowych rozmów po polsku w ośmiu kategoriach. W każdej rozmowie drugie pytanie nawiązuje do pierwszej odpowiedzi.

Średni wynik z trzech ewaluacji wyniósł 2,25 dla Run15 i 1,56 dla OPRD-Bridge po 250 krokach. Trzy oceny tego samego końcowego checkpointu wyniosły 1,55, 1,60 i 1,52. [Dziennik treningu Bridge, dostęp zespołowy](https://forge.coreweave.com/wandb/adamo1139-no/poziomka-oprd-bridge/runs/ypqeduqj).

Ten wynik pozostawia otwarte dwa wyjaśnienia. Uczeń mógł utracić kompetencje albo utracić zdolność wykorzystania zmienionych reprezentacji przez dotychczasowe warstwy wyjściowe. Aby je rozróżnić, ocenimy modele przed i po identycznej fazie OPD oraz po ponownym dopasowaniu samej głowicy i końcowej normalizacji.

### 1.2. Hipotezy

- **H1.** OPRD-Bridge można rozwinąć i poprawić jego skuteczność.
- **H2.** Gęstsza destylacja może przyspieszyć uczenie się modelu.
- **H3.** Adapter, który wyznacza permutacje na podstawie wag, aktywacji i innych dostępnych sygnałów, może odkryć więcej użytecznych połączeń między nauczycielem a uczniem.

## 2. Związek z wcześniejszymi pracami

[OPRD i OPRD-Bridge](https://arxiv.org/pdf/2606.06021#page=22) dostarczają schematu uczenia na trajektoriach ucznia z zamrożonym interfejsem. Na rysunku 12 dopasowanie mostka osiąga maksimum przy randze 8. Nasza kalibracja dała kosinus walidacyjny 0,920 przy randze 8 oraz 0,842 przy 256. Ta obserwacja dotyczy dopasowania projekcji. Wpływ szerokości na jakość wytrenowanego ucznia wymaga osobnego eksperymentu.

[BERT-EMD](https://aclanthology.org/2020.emnlp-main.242/) wykorzystuje transport optymalny do powiązania wielu warstw nauczyciela i ucznia. W Linku wyznaczamy dwa plany na danych kalibracyjnych i zachowujemy je przez cały trening.

[Optimal Transport Depth Up-Scaling (OT-DUS), §4.2–4.3](https://arxiv.org/pdf/2508.08011#page=4) rozwiązuje problem zgodności współrzędnych wewnątrz transformera. Cao, Wang i Aletras dopasowują neurony odpowiadających sobie modułów sąsiednich bloków na podstawie odległości euklidesowej między wektorami wag. Przy tworzeniu nowego bloku uwzględniają, jak dopasowanie wyjścia jednego modułu zmienia układ wejściowy następnego. Tę zasadę nazywają *Transport Matrix Flow*. W Linku badamy analogiczne pytanie dla aktywacji. Czy niezależnie dopasowane stany i przyrosty wskazują zgodne kierunki zmian w przestrzeni ucznia? Zachowujemy architekturę ucznia i nie łączymy wag modeli.

[Plato’s Key](https://arxiv.org/pdf/2612.33762#page=6) wykazuje funkcjonalny transfer reprezentacji faktów po rotacji i skalowaniu. Przy 256 wymiarach autorzy zachowali medianowo 88,6% skuteczności pełnej transformacji. Badali podmianę aktywacji na pojedynczym tokenie w angielskich zadaniach odtwarzania faktów. Trwały zapis wiedzy w wagach polskiego ucznia pozostaje hipotezą. Stąd oddzielamy **wymiar projekcji** od **rozmiaru kanału**. Kanał o ośmiu współrzędnych wewnątrz przestrzeni 256D nie jest równoważny mostkowi PCA rangi 8.

## 3. Metoda

### 3.1. Dwa sygnały na tych samych pozycjach

Oznaczmy przez $h^M_{l,t}$ stan po bloku $l$ modelu $M$ na pozycji $t$, przed końcową normalizacją modelu. $h^M_{0,t}$ jest wejściem pierwszego bloku. Dla każdego bloku zapisujemy

$$
x^{M,H}_{l,t}=h^M_{l,t},\qquad
x^{M,D}_{l,t}=h^M_{l,t}-h^M_{l-1,t}.
$$

Oba modele przetwarzają ten sam ciąg identyfikatorów tokenów. Uczeń generuje nowe odpowiedzi po każdej aktualizacji wag. Strata obejmuje wszystkie rzeczywiste tokeny odpowiedzi bez paddingu i promptu. Różnicę stanów liczymy przed centrowaniem i projekcją. Odjęcie wektorów z różnych lokalnych baz PCA nie dawałoby zmiany w oryginalnym strumieniu.

### 3.2. Kalibracja na zamrożonych modelach

Proponujemy wylosować 4096 promptów z części treningowej i zebrać po jednej odpowiedzi początkowego ucznia. Dzielimy dane według rozmów, zachowując wszystkie warianty jednego promptu w tej samej części. Proponowany podział to 80% do dopasowania i 20% do wyboru połączeń. Zewnętrzny test pozostaje osobny.

Z każdej odpowiedzi pobieramy do 64 pozycji rozłożonych na całej długości. Zachowujemy te same pozycje dla obu modeli i obu sygnałów. Dla krótszych odpowiedzi wykorzystujemy wszystkie dostępne pozycje. Ograniczenie próbkowania dotyczy tylko kalibracji.

Dla każdego sygnału i każdej warstwy szacujemy średnią oraz bazę PCA. Następnie dla każdej z $16\times40=640$ par bloków i obu sygnałów dopasowujemy rotację, skalę i permutacje. Otrzymujemy 1280 kandydatów. Statystyki liczymy partiami. Po ustaleniu baz można akumulować kowariancje krzyżowe w zredukowanej przestrzeni podczas drugiego przejścia po tych samych zapisanych sekwencjach.

### 3.3. Dopasowanie geometrii w pojedynczym połączeniu

Pomijamy indeksy pary i sygnału. Niech $S,T\in\mathbb R^{d\times n}$ zawierają w kolumnach wycentrowane aktywacje po PCA odpowiednio ucznia i nauczyciela. Wyznaczamy

$$
ST^\top=U\Sigma V^\top,\qquad R=UV^\top,\qquad
s=\frac{\lVert S\rVert_F}{\lVert T\rVert_F}.
$$

Dla nowych aktywacji stosujemy zamrożone średnie $\mu$, bazy PCA $P$ o ortonormalnych kolumnach i mapę nauczyciela do układu ucznia

$$
z_S=P_S^\top(x_S-\mu_S),\qquad
z_T=sR P_T^\top(x_T-\mu_T).
$$

Warunek $R^\top R=I$ zachowuje kąty i odległości w wybranej podprzestrzeni przed skalowaniem. PCA może odrzucić informację. Dopuszczamy oba znaki wyznacznika $R$ wynikające z SVD. Nie dodajemy osobnej operacji odbicia, wybielania, swobodnej regresji ani sieci MLP. Jedna dodatnia skala na połączenie wpływa na zgodność norm. Sam kosinus jest na nią niewrażliwy.

### 3.4. Permutacje i kanały

W każdym połączeniu obu sygnałów stosujemy tę samą permutację po obu stronach po rotacji. Przy $d=256$ dzielimy wynik na 32 rozłączne kanały po 8 współrzędnych. Każda z czterech permutacji obejmuje wszystkie współrzędne. Wspólna permutacja zachowuje globalny kosinus. Jej wpływ wynika z doboru sąsiadów wewnątrz osobno normalizowanych kanałów.

Dla każdej pary bloków wyznaczamy osobne permutacje dla stanów i przyrostów. W obu przypadkach wykorzystujemy wszystkie dostępne źródła, które można powiązać z kierunkami w danej przestrzeni. Poniższa lista pozostaje otwarta.

| Źródło | Informacja przydatna przy grupowaniu współrzędnych |
|---|---|
| Wagi obu modeli | Które kierunki odczytują i zapisują te same moduły lub eksperci |
| Aktywacje wewnętrzne attention i MLP/MoE | Które kierunki współaktywują się z odpowiedzią danego modułu na tych samych tokenach |
| Stany ukryte | Które kierunki wspólnie przenoszą informację przez kolejne bloki |
| Przyrosty rezydualne | Które kierunki blok jednocześnie wzmacnia lub osłabia |
| Routing MoE | Jak zależności między kierunkami zmieniają się wraz z wyborem ekspertów i wagami bramek |

Przykładowo dla modułu zapisującego do strumienia rezydualnego przez macierz $W$ możemy opisać pary kierunków macierzą $B W W^\top B^\top$, gdzie $B$ jest liniową częścią projekcji do wspólnego układu. Dla modułu odczytującego ze strumienia używamy $B W^\top W B^\top$. Obliczamy te statystyki wewnątrz każdego modelu. Dzięki temu możemy zestawiać zależności między kierunkami nawet przy różnych szerokościach MLP i liczbach ekspertów. Wagi modeli pozostają w oryginalnym porządku. Permutacje określają grupy współrzędnych w funkcji straty.

Statystyki aktywacji szacujemy na części przeznaczonej do dopasowania. Jako miarę zależności kierunków można wykorzystać korelację **kwadratów** aktywacji po dopasowaniu. Zwykła kowariancja współrzędnych PCA ucznia jest z konstrukcji diagonalna. Cztery kryteria do sprawdzenia to grupowanie współaktywnych kierunków, rozdzielanie ich, równoważenie energii kanałów i ograniczanie powtórzeń par współrzędnych z poprzednich podziałów. Dokładny algorytm wyboru wymaga decyzji przed implementacją. Kontrolą będą cztery stałe losowe permutacje przy identycznym koszcie.

### 3.5. Potencjał uczenia i pojemność adaptera

**Najważniejsza decyzja otwarta dotyczy kosztu transportu.** Dobre dopasowanie po kalibracji może oznaczać, że uczeń już odtwarza daną strukturę. Duży błąd może z kolei wynikać z szumu albo niezgodności funkcji bloków. W obu przypadkach oczekiwany zysk może być mały.

Ograniczamy swobodę adaptera przez ortogonalność, jeden współczynnik skali, wspólne permutacje i całkowite zamrożenie. Pozostaje ryzyko, że dobór podprzestrzeni ukryje istotne różnice. Dlatego dla każdej pary raportujemy oddzielnie

- zgodność na danych dopasowania i walidacji oraz różnicę między nimi,
- udział zachowanej wariancji po obu stronach i stabilność dopasowania w podpróbkach rozmów,
- nadwyżkę zgodności nad kontrolą z przetasowanymi pozycjami oraz kontrolą opartą na samych embeddingach,
- błąd po zamrożeniu i normę gradientu straty względem stanu ucznia na próbce walidacyjnej.

Duży gradient informuje, że strata może zmienić ucznia. Użyteczność tej zmiany trzeba zmierzyć osobno.

**Propozycja do recenzji.** Jeżeli mamy poprawne odpowiedzi referencyjne, mierzymy przewagę nauczyciela na wspólnych prefiksach

$$
A_t=\log p_T(y_t\mid y_{1:t-1},x)-\log p_S(y_t\mid y_{1:t-1},x).
$$

Dla każdej pary porównujemy lukę geometryczną na pozycjach z dodatnim $A_t$ i na pozycjach kontrolnych dobranych pod względem częstości tokenu i długości kontekstu. Sprawdzamy, czy nadwyżka luki powtarza się w różnych rozmowach. Przewaga na wyjściu jest wspólna dla warstw, więc sama nie identyfikuje odpowiedzialnego bloku. Dla tej analizy potrzebujemy wydzielonej próbki referencyjnej spoza testu. Logarytm prawdopodobieństwa tokenu wylosowanego przez ucznia nie potwierdza jego poprawności.

Wariant kontrolny wykorzysta wyłącznie stabilną zgodność walidacyjną. Wariant badany premiuje dodatkowo powtarzalną lukę przy przewadze nauczyciela wśród wystarczająco zgodnych par. Bez referencji możemy badać zgodność i wielkość luki, lecz nie przypisujemy jej kierunku. Wzór kosztu, wagi i źródło referencji pozostają do ustalenia przed treningiem.

### 3.6. Dwa zamrożone plany transportu

Dla $q\in\{H,D\}$ rozwiązujemy oddzielnie metodą Sinkhorna

$$
\min_{\Pi^q\geq0}
\sum_{ij}\Pi^q_{ij}C^q_{ij}
+\varepsilon_q\sum_{ij}\Pi^q_{ij}(\log\Pi^q_{ij}-1),
\qquad
\sum_j\Pi^q_{ij}=\frac{1}{L_S},\quad
\sum_i\Pi^q_{ij}=\frac{1}{L_T}.
$$

Każdy blok Poziomki otrzymuje 1/16 masy, a każdy blok Instruktora dostarcza 1/40 masy w każdym planie. Przy tych ograniczeniach premia zależna wyłącznie od indeksu ucznia lub wyłącznie od indeksu nauczyciela dodaje stałą do celu. **Premia za możliwość uczenia musi zależeć od pary bloków.** Samo wskazanie słabszej warstwy nie zwiększy jej łącznej masy.

W pierwszej wersji zachowujemy pełne plany. Regularizacja entropijna może rozproszyć masę na wiele powiązań. Raportujemy mapy cieplne, błędy sum brzegowych oraz efektywną liczbę połączeń w każdym wierszu. Nie przycinamy niezależnie wierszy do top-k, ponieważ mogłoby to wykluczyć część nauczyciela. Po kalibracji plany pozostają stałe.

### 3.7. Funkcja straty

Niech $c(a,b)=1-\cos(a,b)$ z zabezpieczeniem numerycznym norm. Dla $K$ permutacji i $G$ kanałów oznaczmy przez $z_{k,g}$ fragment wektora po permutacji $k$. Dla każdego połączenia i tokenu proponujemy

$$
\ell=c(z_S,z_T)
+\frac{1}{KG}\sum_{k,g}c(z_{S,k,g},z_{T,k,g})
+0.1\left(\log\frac{\lVert z_S\rVert_2+\delta}{\lVert z_T\rVert_2+\delta}\right)^2.
$$

Współczynnik 0,1 jest wartością startową. Kanały o znikomej energii mogą wzmacniać szum. Przed treningiem mierzymy rozkład ich norm i udział w gradiencie. Dla zbioru pozycji odpowiedzi $\mathcal B$ w całym globalnym batchu

$$
\mathcal L_{Link}=\frac{1}{|\mathcal B|}
\sum_{t\in\mathcal B}\sum_{q\in\{H,D\}}
\lambda_q\sum_{i,j}\Pi^q_{ij}\ell^q_{ijt}.
$$

Proponowany punkt startowy to $\lambda_H=\lambda_D=0.5$. Średnią liczymy po tokenach ze wszystkich procesów treningowych. Gradient przepływa przez stałe projekcje do ucznia. Nauczyciel i parametry adaptera nie otrzymują aktualizacji. Liczba porównań określa koszt obliczeń. Wielokrotne użycie tych samych współrzędnych nie zwiększa liczby niezależnych wymiarów.

### 3.8. Spójność między stanem i przyrostem

Inspirując się OT-DUS, proponujemy diagnostykę na zamrożonych modelach. Dla pary bloków $(i,j)$ oznaczmy przez $F^H_{ij}$ i $F^D_{ij}$ mapy afiniczne z przestrzeni nauczyciela do przestrzeni ucznia. Każda obejmuje centrowanie, PCA, rotację, skalę i powrót przez odpowiednią bazę PCA ucznia z dodaniem jego średniej. Dla tych samych tokenów porównujemy

$$
u=F^H_{ij}(h^T_j)-F^H_{ij}(h^T_{j-1}),\qquad
v=F^D_{ij}(h^T_j-h^T_{j-1}).
$$

Oba końce przyrostu przekształcamy tą samą mapą stanu, aby zmiana bazy między blokami nie udawała zmiany aktywacji. Wektory porównujemy w oryginalnym układzie ucznia, przed podziałem na kanały. Na walidacji raportujemy kosinus i stosunek norm dla par o dużej masie w obu planach. Osobno podajemy masę wspólną planów, czyli sumę minimów ich wag dla każdej pary. Przy niewielkim pokryciu wynik dotyczy tylko wąskiego fragmentu dopasowania.

Rozbieżność może wynikać z różnych podprzestrzeni PCA lub z tego, że baza stanu po bloku słabo opisuje jego wejście. W v0.1 traktujemy pomiar jako propozycję diagnostyczną. Pozostawiamy plany niezależne, bez dodatkowej straty i bez trzeciego planu OT.

## 4. Modele dense i MoE

Punkty pomiarowe znajdują się na wejściu i wyjściu całego bloku, po agregacji wkładów ekspertów po stronie MoE. Pozwala to stosować tę samą stratę przy różnych liczbach ekspertów, różnych top-k oraz różnych szerokościach warstw.

| Nauczyciel → uczeń | Zasada kalibracji i kontroli pokrycia |
|---|---|
| dense → dense | Próbkowanie według rozmowy i pozycji |
| dense → MoE | Dodatkowo pokrycie ekspertów ucznia |
| MoE → dense | Dodatkowo pokrycie ekspertów nauczyciela |
| MoE → MoE | Dwa osobne rozkłady routingu bez parowania numerów ekspertów |

Jeżeli routing jest dostępny, zapisujemy częstość wyboru ekspertów i masę ich bramek. Porównujemy naturalne próbkowanie z ograniczonym zwiększeniem udziału pozycji aktywujących rzadkich ekspertów. Walidacja zachowuje naturalny rozkład. Przy braku dostępu do routingu raportujemy brak tej diagnostyki. Zamrożenie routera Poziomki w pierwszej próbie ułatwi porównanie z Bridge. Nawet przy stałych wagach routera zmiany aktywacji mogą zmienić wybór ekspertów.

Pierwsza para testuje tylko dense → MoE. Pozostałe trzy konfiguracje są wymaganiem projektowym do późniejszej weryfikacji. Wspólny tokenizer ogranicza zakres v0.1 niezależnie od rodzaju bloków.

## 5. Protokół eksperymentalny

### 5.1. Fazy i artefakty

1. **Analiza wag i zebranie aktywacji.** Ustalamy wersje modeli, tokenizera, promptów, ziarna losowe i podział rozmów. W manifeście odnotowujemy wykorzystane macierze wag, miejsca pomiaru aktywacji i niedostępne źródła. Zapisujemy sekwencje i indeksy pozycji potrzebne do odtworzenia kalibracji.
2. **Kalibracja adaptera Link.** Wyznaczamy oba zestawy baz, rotacji, skal, permutacji i planów OT. Zapisujemy adapter, manifest i raport walidacyjny. Ponowne wczytanie powinno odtwarzać projekcje i stratę na ustalonej próbce. To pierwszy planowany etap implementacji po recenzji.
3. **Destylacja geometrii.** Startujemy z Run15. Generujemy świeże odpowiedzi i aktualizujemy ucznia przy stałym adapterze. Monitorujemy obie straty, ich gradienty, KL, długości, powtórzenia i routing. Zachowujemy checkpointy do niezależnego pomiaru.
4. **Odzyskanie jakości wyjścia.** Do odzyskania jakości rozważamy OPD lub [PowerOPD](https://arxiv.org/abs/2606.17199). Jeśli zachowamy składnik geometryczny, użyje tych samych zamrożonych rotacji i permutacji. Czyste OPD działa na wyjściu modelu.

### 5.2. Porównania i kryterium sukcesu

TBD

### 5.3. Ablacje i wykonalność

Dla H2 mierzymy czas i GPU-godziny do osiągnięcia ustalonego wcześniej poziomu jakości na walidacji. Dla H3 porównamy permutacje wyznaczone z samych aktywacji, z samych wag i ze wszystkich dostępnych źródeł przy tych samych bazach, rotacjach i planach OT. Liczba niezerowych elementów planu nie mierzy użyteczności połączeń. Dla wybranych par sprawdzimy, czy pominięcie ich wkładu w stratę pogarsza wynik walidacyjny po takim samym budżecie treningu.

W pierwszej kolejności porównamy stałe parowanie głębokości z OT przy tej samej projekcji, same stany z oboma sygnałami oraz losowe permutacje z wyuczonymi. Dalej sprawdzimy koszt uwzględniający lukę, wpływ norm i szerokość projekcji. W każdym porównaniu zmieniamy jeden czynnik. Szersze projekcje 512 i 1024 pozostają opcją po pomiarze kosztu wariantu 256.

Na ośmiu RTX 3090 Ti planujemy zachować jeden proces generacji, jeden nauczyciela i sześć procesów treningowych FSDP. Dla 40 tys. tokenów odpowiedzi, 40 bloków, dwóch sygnałów i 256 współrzędnych same cele nauczyciela w BF16 zajmują ok. 1,53 GiB na krok przed podziałem między procesy. To oszacowanie pomija bufory i autograd. Nauczyciel może wysyłać jedną projekcję PCA na blok i sygnał. Rotacje zależne od pary stosujemy po stronie ucznia. Koszt pełnych planów mierzymy partiami połączeń przed wyborem długości treningu.

## 6. Zakres v0.1 i decyzje do recenzji

| Ustalone | Do zatwierdzenia |
|---|---|
| Dwa zamrożone plany OT z pełnym pokryciem | Wzór kosztu, regularizacja i kontrola przewagi nauczyciela |
| PCA, centrowanie, Procrustes i jedna skala na połączenie | Wymiar 256 oraz tolerancje numeryczne |
| Permutacje z wag, aktywacji i innych dostępnych sygnałów | Łączenie źródeł, cztery podziały i kanały po 8 |
| Nadzór globalny i lokalny | Wagi strat, wpływ norm i obsługa słabych kanałów |
| Obsługa czterech kierunków dense/MoE | Wielkość próbki, korekta częstości ekspertów i źródło referencji |
| Oddzielna ocena po odzyskaniu jakości | Budżet GPU, wariant OPD i progi zatrzymania |

Poza v0.1 pozostają aktualizacje mapowania w trakcie treningu, wieloskalowe delty, osobne straty attention i MLP, wybielanie, nieliniowe adaptery oraz dobieranie warstw przez eksperymentalne podmiany aktywacji. Pierwszy przegląd powinien rozstrzygnąć, jak odróżnimy użyteczną lukę od niedopasowania, zanim koszt transportu utrwali tę decyzję na cały trening.

## Plan v0.2 · 25 grudnia 2026

Zachowujemy globalny nadzór nad stanami ukrytymi. Oddzielne zamrożone plany
transportu obejmą wynik attention po projekcji wyjściowej oraz wynik FFN
po agregacji ekspertów. Wariant lokalny FFN ograniczy propagację jego straty
do parametrów tego modułu. Delta całego bloku pozostaje kontrolą eksperymentalną.
Każdy z czterech sygnałów ma własne PCA, rotacje i permutacje kanałów.

Dla wspólnego słownika planujemy osobne dopasowanie relacji kosinusowych
między wierszami embed_tokens i między wierszami lm_head. Głowica będzie
trenowalna. Sygnał OPD ma kontrolować rozkład wyjściowy. Dobór współczynników
oraz wielkości partii pozostaje otwarty. D7 i D8 to pomiary diagnostyczne.

## v0.3 White Conditional

### Podstawa wyboru wariantu

D16–D19, 26 grudnia 2026. D16 i D17 wykorzystują 64 odpowiedzi z D9
i pełne macierze attention w blokach 1, 5, 8 i 16. D12 pokazał, że
próbka 8192 współrzędnych może odwrócić znak cosinusa. D17 porównuje
gradienty z czterema domenami po 32 przykłady. Norma zbiorczego gradientu
attention wynosi 0,030291 dla Conditional i 0,000601 po wybieleniu.

D16 podaje udział V w energii gradientu QKV. D18 mierzy efektywną rangę
PR projekcji O dla pierwszych 16 odpowiedzi. Kolejne kolumny dotyczą
gradientu, zmiany wag głównych FP32 oraz różnicy wag po konwersji do BF16.

| Blok | V Conditional | V White Conditional | PR O Conditional, grad | PR O White, grad | PR O White, Adam | PR O White, BF16 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 98,88% | 99,56% | 1,07 | 1,07 | 7,66 | 349,20 |
| 5 | 84,28% | 92,37% | 3,48 | 17,32 | 18,84 | 708,32 |
| 8 | 79,09% | 85,67% | 4,38 | 17,18 | 19,10 | 758,41 |
| 16 | 85,10% | 61,97% | 1,60 | 5,50 | 6,91 | 202,55 |

Dla Q w bloku 8 PR White Conditional zmienia się z 1,28 przez 15,65
do 4,74. Zaokrąglenie może zmieniać rangę w obu kierunkach.

D19 mierzy pojedynczy odwracalny krok AdamW z LR 5e-6 na Run15.
Średnie zmiany względem Run15 obejmują po 16 przykładów testowych
z matematyki, logiki, kodu i czatu. Ujemna zmiana oznacza niższą stratę.
Procent zmian BF16 odnosi się do parametrów otrzymujących gradient.

| Wariant | Zmienione % | Δ forward KL | Δ NLL |
|---|---:|---:|---:|
| CKA | 2,31368 | −0,000166 | −0,000491 |
| PowerOPD | 2,64664 | −0,000331 | −0,000270 |
| Pool0 | 0,47836 | −0,000457 | −0,001116 |
| Conditional | 0,20577 | −0,000630 | −0,000971 |
| White Pool0 | 0,24782 | +0,000142 | −0,000401 |
| White Conditional | 0,08131 | −0,001473 | −0,002121 |
| Local Mix | 0,34941 | −0,000542 | −0,000223 |
| CKA Mix | 1,82119 | +0,000000071 | +0,000461 |
| White Mix | 0,16727 | −0,001219 | −0,001128 |

| White Conditional | Δ forward KL [CI95] | Δ NLL [CI95] |
|---|---:|---:|
| Matematyka | −0,002212 [−0,004424, +0,000092] | −0,003864 [−0,006699, −0,000977] |
| Logika | −0,002655 [−0,006241, +0,000935] | −0,002350 [−0,007992, +0,002622] |
| Kod | +0,000218 [−0,000856, +0,001348] | +0,000047 [−0,001256, +0,001453] |
| Czat | −0,001245 [−0,002365, −0,000158] | −0,002320 [−0,004236, −0,000426] |

Przedziały bootstrap są osobne dla każdej metryki, bez korekty wielokrotnych
porównań. Przykłady współdzielą szablony. Pomiary kontrolne D15 i D19 różnią
się między przebiegami. Przyczyna pozostaje otwarta. Wynik Łodygi po 100
krokach pozostaje do zmierzenia.

### Strata i przepływ gradientu

Każdy model zachowuje pełną szerokość, 2048 dla Run15 i 4096 dla Instruktora
Lotnictwa 7B 2. Plan conditional D9 przypisuje kolejnym blokom ucznia
wyjścia bloków nauczyciela 1, 3, 4, 6, 7, 8, 10, 11, 12, 13, 14, 22,
25, 29, 36 i 40. Liczymy stany po bloku, przed końcową normalizacją.

Dla każdego miejsca i każdego modelu odejmujemy średnią globalną oraz
poprawkę zależną od ID tokenu. D9 używa 1024 najczęstszych ID i wygładzania
o sile 8 obserwacji. Dla pozostałych ID poprawka wynosi zero. Z uzyskanych
reszt na 256 odpowiedziach kalibracyjnych estymujemy średnią μ i kowariancję Σ.
Dla wektorów wierszowych stosujemy

$$
LL^T=Σ+0.1\,\mathrm{tr}(Σ)I/d,\qquad u(x)=\mathrm{normalize}((x-μ)L^{-T}).
$$

Każdy token odpowiedzi opisuje 128 iloczynów skalarnych z tak samo
przekształconymi kotwicami D9. Minimalizujemy średni kwadrat różnic
między uczniem i nauczycielem po wszystkich tokenach odpowiedzi, blokach
ucznia i kotwicach. Pomijamy prompt i padding. Adapter i cele są w FP32.
Kalibracja odtwarza statystyki z danych D9 raz przed treningiem.

Każdy blok poza pierwszym otrzymuje odłączone wejście. Pierwszy blok
przekazuje gradient do embed_tokens. Routery, końcowa norma i lm_head
pozostają zamrożone. PP6 przesyła aktywacje do kolejnego etapu, po czym
wykonuje lokalny backward bez odsyłania gradientów aktywacji. Zachowujemy
globalny clipping i synchronizację wag z SGLang. KL służy do monitorowania.
W tym wariancie wyłączamy PCA, Procrustesa, osobne straty attention i FFN,
Top16 oraz PowerOPD.

### Uruchomienie na riggu

Najpierw kalibracja i trzy kroki bez zapisu wag.

```bash
ROOT=/media/nvme_2tb/maked/poziomka_link
PY=/media/nvme_2tb/maked/poziomka_oprd_bridge/.venv-train/bin/python
export LINK_ADAPTER="$ROOT/adapter/white-v03.pt"
"$PY" -u link_v3.py --d9 "$ROOT/diagnostics-v03-20261225-230836" \
  --devices cuda:1 cuda:2 --work cuda:3 --ridge 0.1 --out "$LINK_ADAPTER"

LINK_PARALLEL=pp6 LINK_OBJECTIVE=link-v3 \
LINK_OUT="$ROOT/runs/smoke-white-v03-$(date +%Y%m%d-%H%M%S)" \
bash run_rig.sh train --steps 3 --global-batch-size 64 --micro-sequences 4 \
  --lr 1e-5 --warmup-steps 5 --eval-n 8 --no-checkpoints
```

Po sprawdzeniu smoke uruchamiamy 100 kroków od Run15 w nowym katalogu.
AdamW utrzymuje wagi główne w FP32. Przy wymianie rolling potrzebne
jest miejsce na dwie kopie wag. Zalecany zapas na riggu to 50 GB.

```bash
ROOT=/media/nvme_2tb/maked/poziomka_link
LINK_ADAPTER="$ROOT/adapter/white-v03.pt" LINK_PARALLEL=pp6 LINK_OBJECTIVE=link-v3 \
LINK_OUT="$ROOT/runs/white-v03-100steps-$(date +%Y%m%d-%H%M%S)" \
bash run_rig.sh train --steps 100 --global-batch-size 64 --micro-sequences 4 \
  --lr 1e-5 --warmup-steps 5 --weight-decay 0 --grad-clip 1 \
  --eval-every 50 --eval-n 200 --rolling-save-every 25 --save-every 100 \
  --wandb-project poziomka-oprd-link
```

### Wariant 1050 kroków z lokalnym PowerOPD

Wariant `link-v3-poweropd` wykorzystuje ten sam adapter White Conditional
i dodaje do średniej straty geometrycznej średnią stratę PowerOPD na
wylosowanych tokenach odpowiedzi. Każdy token ma nagrodę
`p_teacher(token)^10 − p_rollout(token)^10` z odłączonym gradientem.
Współczynnik 0,001 jest wartością startową. AdamW może zmienić względną
skalę aktualizacji, szczególnie w głowicy i normie końcowej.

Bloki 1–15 i embeddingi dostają tylko lokalny sygnał geometryczny.
Blok 16 otrzymuje oba sygnały, końcowa norma i lm_head tylko PowerOPD.
Routery pozostają zamrożone. PP6 przesyła między etapami tylko aktywacje.
W logach `loss = white_conditional_mse + power_weighted`, gdzie
`power_weighted = 0.001 × opd_surrogate`. Czysty `link-v3` zostaje
dostępny jako kontrola.

Smoke bez zapisu wag, następnie osobny start z Run15. Budżet 1050 kroków
oszacowano dla czystego v0.3. Czas wariantu z PowerOPD wymaga pomiaru.

```bash
ROOT=/media/nvme_2tb/maked/poziomka_link
export LINK_ADAPTER="$ROOT/adapter/white-v03.pt"
export LINK_PARALLEL=pp6 LINK_OBJECTIVE=link-v3-poweropd

LINK_OUT="$ROOT/runs/smoke-white-power-$(date +%Y%m%d-%H%M%S)" \
bash run_rig.sh train --steps 3 --global-batch-size 64 --micro-sequences 4 \
  --lr 1e-5 --warmup-steps 5 --power-alpha 10 --power-weight 0.001 \
  --eval-n 8 --no-checkpoints

LINK_OUT="$ROOT/runs/white-power-1050steps-$(date +%Y%m%d-%H%M%S)" \
bash run_rig.sh train --steps 1050 --global-batch-size 64 --micro-sequences 4 \
  --lr 1e-5 --warmup-steps 5 --lr-schedule constant --weight-decay 0 --grad-clip 1 \
  --power-alpha 10 --power-weight 0.001 --eval-every 50 --eval-n 200 \
  --rolling-save-every 25 --save-every 1050 --wandb-project poziomka-oprd-link
```

## White Conditional PowerOPD 1000 · D20–D21

Run15, GBS 64, 1000 kroków, 64 000 odpowiedzi, α=10, współczynnik 0,001.
[W&B](https://forge.coreweave.com/wandb/adamo1139-no/poziomka-oprd-link/runs/v3jlkgbj).
Ewaluacja na 199 promptach przy limicie 256 tokenów.

| Krok | K1 | K3 | KL seq | Długość | Ucięte |
|---:|---:|---:|---:|---:|---:|
|0|0.6480|0.6222|94.51|145.85|29.15%|
|100|0.6303|0.6481|97.11|154.07|31.66%|
|200|0.9825|0.9793|225.37|229.38|85.93%|
|300|0.9566|0.9293|244.15|255.23|99.50%|
|400|2.2155|2.1495|565.49|255.25|99.50%|
|500|0.7991|0.7422|204.56|256.00|100%|
|600|0.6907|0.6553|175.23|253.70|98.99%|
|700|0.4986|0.5002|125.24|251.17|97.49%|
|800|0.3908|0.3471|99.65|255.01|98.99%|
|900|0.3617|0.3299|92.01|254.37|98.99%|
|1000|0.3654|0.3187|93.37|255.53|98.99%|

Sonda greedy dała 8/12 odpowiedzi z samych nowych linii i 4/12 z interpunkcją,
białymi znakami i U+FFFD. Łodygę pominięto. Publikacja na riggu przez
`python publish_v03.py --publish` pozostawia lokalne wagi.

### Diagnostyka bez treningu

```bash
PY=/media/nvme_2tb/maked/poziomka_oprd_bridge/.venv-train/bin/python
DIAG20=/media/nvme_2tb/maked/poziomka_link/diagnostics-collapse-$(date +%Y%m%d-%H%M%S)
"$PY" -u probe_collapse.py --out "$DIAG20"
grep 'forward_kl=' "$DIAG20/results.md"
```

D20 używa walidacji D9 (odpowiedzi Run15 bez gwarancji poprawności)
i po 16 przykładów testowych z probe_domains na domenę. WC na wszystkich
tokenach odpowiedzi, średnie po odpowiedziach. CKA, widmo kowariancji,
PR, ranga entropijna i wspólni sąsiedzi (do 10) na maksymalnie czterech
pozycjach na odpowiedź oraz oddzielnie na końcach promptów. Attention i FFN
oznaczają wyjścia modułów w blokach wskazanych przez plan D9.
Widma i wyniki jednostkowe są w plikach JSON domen. Przy małych próbach
CKA może być zawyżone, a ranga ograniczona liczbą obserwacji.

D21 stosuje final norm i głowicę każdego modelu na końcu promptu.
P(space) obejmuje tokeny dekodowane wyłącznie do białych znaków, P(end)
dotyczy im_end. Logit lens pośrednich bloków jest przybliżeniem.
H_gate i H_usage to średnia entropia wag ekspertów na token i entropia
ich średnich w odpowiedzi. Brak wartości oznacza brak odczytu routingu.
NLL i KL nauczyciel→model na stałych prefiksach. NLL after k pomija k
pierwszych tokenów, liczebność w nawiasach. Dryf L2 względem Run15 w drift.json.

Plan naprawy obejmuje wyłącznie SFT całej sieci przy zamrożonych routerach.
Run15 przeszedł już duże SFT na tym zbiorze. Porównanie z jego oryginalnym
wynikiem mierzy odzyskanie jakości, nie izoluje efektu dodatkowych kroków SFT.

## D22 · SFT PP8 z White Conditional PowerOPD 1000

Na riggu zwolnić GPU 0–7, w tym serwer SGLang. W katalogu repozytorium:

```bash
bash run_sft_pp8.sh prepare
bash run_sft_pp8.sh smoke
bash run_sft_pp8.sh train
```

Skrypt prepare używa pełnego sft.jsonl z cpral/polskie-sprawy-v8-jakosc50.
Można ustawić SFT_SOURCE na ścieżkę do lokalnego JSONL. W razie braku domyślnego
pliku pobiera 2,22 GB z HF. Wybiera pełne rozmowy do 2048 tokenów z oceną co
najmniej 50, meta.thinking=off, bez reasoning_content, z wyłączeniem ID z pliku
promptów 2k. Losowanie bez powtórzeń, seed 221. Osobne 128 rozmów walidacyjnych.
Lokalna próba na szablonie Run15 v13 dała 14 295 622 tokeny treningowe, w tym
11 859 086 celów. Maska generation obejmuje wszystkie tury asystenta od pustego
bloku think po im_end. Gotowy cache zajmuje około 142 MiB. Przy ponownym
uruchomieniu z tym samym cache pomijamy prepare.

Smoke obejmuje dwa kroki na 32 najdłuższych rozmowach, bez eksportu i W&B.
Trening startuje ponownie z WC1000, dwa bloki na GPU, gradient przez wszystkie
etapy, zamrożone routery. CE uśredniona po tokenach asystenta. Jedno przejście
przez 20 000 rozmów, 312 batchy po 64 i ostatni 32. AdamW, stały LR 1e-5 po
5 krokach rozgrzewki, weight decay 0, globalny clipping 1. Walidacja przed
treningiem, po 1, 5, 10, co 25 i na końcu. metrics.jsonl i W&B. Eksport HF
samych wag z konfiguracją i tokenizerem co 50 kroków (rolling/latest) i
step_00313 na koniec. Dwie kopie po około 7,7 GiB. Bez stanu optymalizatora.

### Wynik D22 i kontrola D23

[Trening D22](https://forge.coreweave.com/wandb/adamo1139-no/poziomka-oprd-link/runs/6byswnur)
zakończony. `wc1000-sft-pp8-train-20261226-152831/step_00313`, walidacja CE
0,610512 na 71 368 tokenach docelowych w 128 rozmowach, szczyt 11,28 GiB.
Łodyga z samplerem Poziomki, trzy przebiegi tego samego checkpointu
2,52 / 2,51 / 2,39, SD 0,07. Polszczyzna 94%, pustych tur 0.

| Model | Wynik | T1 | T2 | Piśm. | Role | Wnios. | Mat. | Kod | Ekstr. | Ścisłe | Human. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Run15 | 2,25 | 2,46 | 2,03 | 3,12 | 3,52 | 2,05 | 1,72 | 0,95 | 0,93 | 2,50 | 3,20 |
| WC1000 + SFT20k | 2,47 | 2,66 | 2,28 | 3,67 | 3,62 | 2,00 | 1,62 | 1,15 | 1,28 | 2,90 | 3,57 |

Do powtórki D20–21 użyć `probe_collapse.py --sft /ścieżka/step_00313 --out NOWY_KATALOG`.
D23 odkładamy. Run15 przeszedł już SFT na całym zbiorze. Wynik 2,47 dotyczy
pełnej sekwencji WC1000 + SFT20k. Udział poszczególnych etapów pozostaje otwarty.

### D20–D21 po D22 · 26 grudnia 2026

Katalogi `diagnostics-collapse-20261226-144447` i `diagnostics-recovered-20261226-165840`.
Te same prefiksy, adapter i plan D9. W tabeli SFT oznacza WC1000 + SFT20k.
Zachowana część spadku MSE = (Run15 − SFT) / (Run15 − WC1000).

| Domena | n | WC Run15 | WC WC1000 | WC SFT | Zachowana część | Forward KL Run15 → SFT | NLL Run15 → SFT |
|---|---:|---:|---:|---:|---:|---|---|
| cal_val |64|0.0007633|0.0004359|0.0007159|14.5%|0.52208 → 0.52875|0.99335 → 1.02097|
| math |16|0.0007842|0.0004428|0.0007371|13.8%|0.61492 → 0.62032|2.09706 → 2.09930|
| logic |16|0.0008084|0.0004494|0.0007591|13.7%|0.64479 → 0.62988|2.74030 → 2.75478|
| code |16|0.0007464|0.0003812|0.0007158|8.4%|0.33587 → 0.29927|0.50613 → 0.52968|
| chat |16|0.0007732|0.0004468|0.0007280|13.8%|0.53455 → 0.51361|1.81338 → 1.79637|

Warstwa 16 ucznia, warstwa 40 nauczyciela, cal_val. CKA względem nauczyciela.

| Widok | Rząd entropijny Run15 → WC1000 → SFT | CKA Run15 → WC1000 → SFT | Ślad kowariancji Run15 → WC1000 → SFT |
|---|---|---|---|
| prompt |46.29 → 4.28 → 46.36|0.735 → 0.627 → 0.748|70652 → 4414 → 73018|
| hidden |101.98 → 39.60 → 107.17|0.522 → 0.200 → 0.503|114781 → 7207 → 116153|
| attention |110.54 → 7.71 → 113.21|0.280 → 0.165 → 0.275|2450 → 580 → 2611|
| ffn |30.15 → 11.41 → 32.42|0.175 → 0.109 → 0.155|26898 → 957 → 26910|
| anchors |55.68 → 9.14 → 63.37|0.170 → 0.105 → 0.209|0.08931 → 0.00587 → 0.08120|

CKA kotwic po SFT przewyższa Run15 w blokach 1 i 12–16, jest niższe w blokach 2–11.

### Routing po D22 na cal_val

Średnia po 64 odpowiedziach z różnicy H_usage − H_gate w natach.
Miara opisuje zmienność rozkładu wag ekspertów między pozycjami w jednej
odpowiedzi. Nie sprawdza zgodności identyfikatorów ekspertów między modelami.

| Blok | Run15 | WC1000 | SFT20k |
|---:|---:|---:|---:|
|2|1.33781|1.19037|1.31793|
|3|0.46970|0.54392|0.46810|
|4|0.81400|0.53672|0.81151|
|5|0.78789|0.42650|0.79591|
|6|0.84103|0.36340|0.84627|
|7|1.07830|0.67463|1.10414|
|8|0.71761|0.35129|0.74235|
|9|0.61904|0.11710|0.63669|
|10|0.80075|0.45384|0.81162|
|11|0.92365|0.24021|0.94428|
|12|0.58672|0.11309|0.60879|
|13|0.60633|0.21924|0.62318|
|14|0.52559|0.01554|0.54366|
|15|0.51555|0.01755|0.53052|
|16|0.69487|0.01739|0.69949|

Średnia po 15 blokach MoE wynosi 0,75459 dla Run15 i 0,76563 po SFT.
W bloku 16 średnie prawdopodobieństwo białych znaków na pierwszej pozycji
wynosi odpowiednio 0,000002556, 0,677792 i 0,000002426.
WC MSE po SFT jest niższe niż w Run15 w 16/16 bloków. Blok 1 odpowiada
za 47,5% łącznej różnicy, bloki 1–4 za 79,8% (równe wagi bloków).

## LINK v0.4 · pilotaż z Run15

D20 pokazało spadek WC MSE mimo utraty zmienności reprezentacji i wzrostu
NLL na stałych prefiksach. Hipoteza v0.4 zakłada, że utrzymanie rozrzutu
relacji z kotwicami i nadzoru językowego we wszystkich blokach ograniczy
to zjawisko. Wagi i progi są eksperymentalne.

Zostają zamrożone routery, adapter White Conditional v0.3 i plan D9.
Wszystkie 16 bloków, embedding, końcowa norma i LM head dostają gradient
językowy. Jeden krok AdamW obejmuje dwa przebiegi wstecz PP6.

1. Na 64 odpowiedziach ucznia liczymy PowerOPD (α=10, waga 1) i geometrię
   (waga 0,02). Dla każdej warstwy centrujemy projekcje na 128 kotwic
   po tokenach odpowiedzi w mikrobatchu, bez paddingu. Przy jednym tokenie
   pomijamy centrowanie. Strata to 1 − cosinus macierzy po spłaszczeniu
   + 0,1 × kwadrat odległości wektorów odchyleń standardowych podzielony
   przez ślad kowariancji nauczyciela + 0,1 × kwadrat normy Frobeniusa
   różnicy kowariancji znormalizowanych własnym śladem. Średnia po blokach,
   mikrobatche ważone liczbą tokenów. WC MSE pozostaje metryką.
2. Na 8 rozmowach z cache D22 liczymy CE na pozycjach asystenta z wagą
   0,2 i własnym mianownikiem. Przez 200 kroków wykorzystamy 1600 rozmów.
   Oba gradienty sumujemy w FP32 przed wspólnym clippingiem do 1.
   Statystyki obciążenia ekspertów obejmują oba przebiegi.

LR 5e-6, warmup 5 kroków, GBS rolloutów 64, limit odpowiedzi 256.
W kroku 0 i co 25 kroków sprawdzamy 64 prompty oraz NLL na pierwszych
32 rozmowach walidacyjnych D22 ze stałymi prefiksami. Przerywamy przed
zapisem wag przy NLL powyżej 135% początkowej wartości, ponad 10% pustych
odpowiedzi po usunięciu tokenów specjalnych i białych znaków lub odsetku
uciętych powyżej max(65%, początkowy + 20 pp). Powód trafia do
`early_stop.json`. Poprzedni udany zapis pozostaje w `rolling/latest`.
Przy pełnym przebiegu zapisujemy też `step_00200`. Zapisy zawierają wagi
bez stanu optymalizatora. Na końcu sprawdzamy generację, Łodygę i D20–21.

Na riggu, z wolnymi ośmioma GPU i istniejącym cache D22 oraz adapterem:

```bash
bash run_v04.sh smoke && bash run_v04.sh train
```

Smoke wykonuje trzy kroki bez zapisu, ocenia 16 promptów i 32 stałe rozmowy.
Właściwy trening startuje ponownie z Run15.

### v0.4 · przerwanie zapisu po kroku 50

Run 52quks83, ewaluacja 64 promptów. K1 0,6110, K3 0,5896, średnia długość
130,98, ucięte 14/64, puste 0/64, fixed NLL 0,67095. ENOSPC podczas
serializacji rolling 50. Ostatni spodziewany kompletny eksport to 25.

`bash run_v04.sh warm /ścieżka/do/poprzedniego/runu` wczytuje rolling/latest
z pierwotnego treningu, sprawdza oznaczenie kompletności, pochodzenie
i ustawienia, odtwarza pozycję w promptach i replay oraz zachowuje progi
z kroku 0. Nowy katalog i W&B, świeży AdamW i warmup, bez odtwarzania RNG
generatora ani kopii FP32. Przy starcie i przed zapisem sprawdzamy wolne
miejsce. Rezerwa to jedna kopia końcowa i 1 GiB. Rolling wymaga dodatkowo
miejsca na nowy eksport. W kroku końcowym zapisujemy tylko step_00200.

### v0.4 · geo75

`bash run_v04.sh geo75` startuje od Run15 na 75 kroków. Wagi LINK 0,20,
PowerOPD 1, SFT 0,01. Dla średnich wartości strat z kroków 59–62 wariantu
bazowego daje to około 87%, 10% i 3% wartości sumy. Proporcje gradientów
pozostają nieznane. Bez zmian w liczbie rozmów, LR i ochronie przed kolapsem.
Porównanie po 75 krokach na tych samych promptach. Eksport końcowy step_00075.

### v0.4.1 · balansowanie gradientów PP6

`bash run_v04.sh balance-smoke` wykonuje 3 kroki z pomiarem w 1 i 3, bez
zapisu. `bash run_v04.sh balance75` startuje osobno z Run15. Pilot wykonuje
75 kroków z pomiarem w 1, 11, 21, …, 71. Walidacja i zapis co 25 kroków.
Pozostają LR 5e-6, zamrożone routery, 64 odpowiedzi i 8 rozmów replay.

Każdy krok ma osobne przebiegi ucznia dla PowerOPD, LINK i SFT. Dwa pierwsze
korzystają z tej samej generacji i odpowiedzi nauczyciela. Sumujemy gradienty
FP32 po mikrobatchach każdego celu przed skalowaniem. Przechowujemy sumę
ważoną i bieżący gradient. Rozdzielenie celów kosztuje dodatkowy przebieg
ucznia w każdym kroku. Statystyki routerów uwzględniają oba przebiegi rolloutów.

Grupy to embedding, każdy blok osobno, końcowa norma i LM head. Dla każdej
grupy i celu mierzymy normę L2. Docelowe proporcje LINK/PowerOPD/SFT wynoszą
85/10/5 dla embeddingu i bloków oraz 0/2/1 dla normy i głowicy. Współczynnik
to ułamek docelowy razy początkowa norma PowerOPD grupy podzielona przez EMA
normy danego celu. Przy zerowej normie PowerOPD skalę ustala pierwszy niezerowy
cel. EMA zaczyna od pierwszego pomiaru, później zachowuje 95% poprzedniej
wartości. Normy ≤ 1e-12 pomijamy. Po inicjalizacji zmiana współczynnika mieści
się w zakresie ×0,5 do ×2. Między pomiarami współczynniki są stałe.

W metrics.jsonl i W&B zapisujemy np. balance/block08/link_norm, link_weight
i link_share z tym samym prefiksem. grad_share_link, grad_share_power i
grad_share_sft to średnie udziałów z 16 bloków. Udział to ważona norma
podzielona przez sumę ważonych norm przed dodaniem wektorów, clippingiem i
AdamW. Kierunki mogą się znosić. Pole loss pokazuje sumę trzech nieważonych
strat do diagnostyki. Dla różnych współczynników w każdym bloku nie istnieje
jedna wspólna ważona suma tych strat opisująca aktualizację.

### Łodyga · v0.4 ze stałymi wagami, krok 100

Trzy oceny jednego checkpointu dały 2,00 / 2,40 / 2,42. Uwzględniamy wszystkie.
Średnia 2,27, SD 0,24, tury 2,53 i 2,02, polszczyzna 91%, pustych tur 0.
Run15 osiągnął 2,25, a WC1000 po SFT20k 2,47. Rozrzut ocen przekracza różnicę
średnich v0.4 i Run15. Nie zaobserwowano kolapsu do kroku 100. W v0.3
gwałtowny wzrost ucięć wystąpił między pomiarami 100 i 200.

| Model | Piśm. | Role | Wnios. | Mat. | Kod | Ekstr. | Ścisłe | Human. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Run15 | 3,12 | 3,52 | 2,05 | 1,72 | 0,95 | 0,93 | 2,50 | 3,20 |
| v0.4-100 | 3,38 | 3,92 | 1,73 | 1,33 | 0,63 | 1,25 | 2,46 | 3,47 |

Trening obejmował 6400 odpowiedzi i 800 rozmów SFT. Osobnej naprawy po
treningu nie było. Porównanie z WC1000 + SFT20k zmienia jednocześnie
geometrię, sposób propagacji gradientów, długość treningu i dawkę SFT.

### v0.4.1 · balance200

`bash run_v04.sh balance200` startuje z Run15 na 200 kroków z tym samym
balansowaniem co balance75. Ewaluacja co 25 kroków, trwałe zapisy po 100
i 200 krokach, rolling na pozostałych wielokrotnościach 25 przy dostępnym
miejscu. Krok 100 umożliwia porównanie ze statycznym v0.4-100. Krok 200
obejmuje przedział, w którym zaobserwowaliśmy wzrost ucięć w v0.3.

### v0.4.1 · balance250

Pierwszy przebieg balance200 zatrzymał się przed zapisem 150. Fixed NLL na
32 stałych rozmowach wynosiło 0,67079 w kroku 0, 0,88087 w 125 i 0,97911
w 150. Próg 1,35 × 0,67079 pozostaje aktywny.

`bash run_v04.sh balance250` ładuje rolling/step_00125 z przebiegu
link-v04-balance200-20261226-193839 i wykonuje kroki 126–250. Świeży AdamW,
LR od 1e-6 do 5e-6 przez pięć kroków. Pierwszy pomiar norm w kroku 126
inicjalizuje nową EMA. Współczynnik 0,8 co krok daje okres półtrwania
3,11 kroku. Docelowe udziały norm LINK/PowerOPD/SFT wynoszą 70/10/20
we wszystkich blokach i embeddingu. W głowicy i końcowej normie PowerOPD
do SFT wynosi 1 do 2. Kolejność promptów i replay odtwarzamy od pozycji
po kroku 125. Nowy katalog i W&B, osobny eksport końcowy step_00250.

### balance250-cov5 · wznowienie z 125

Poprzednie wznowienie 70/10/20 osiągnęło fixed NLL 0,92852 w kroku 150.
Nowy wariant `bash run_v04.sh balance250-cov5` startuje z tego samego
checkpointu 125. Kroki 126–250, warmup 5, EMA 0,8 co krok, ewaluacja co
25 kroków. Cele udziałów norm LINK/PowerOPD/SFT wynoszą 50/10/40 w każdym
bloku i embeddingu. W głowicy i końcowej normie PowerOPD/SFT wynosi 20/80.
Geometria to geo_corr + 0,1 × geo_var + 5 × geo_cov.

Próg fixed NLL to +200% od oryginalnego kroku 0, czyli 3 × 0,67079 ≈ 2,01237.
Dopuszcza znaczną degradację. Pozostają progi pustych i uciętych odpowiedzi.
Przy przekroczeniu progu po aktualizacji zapisujemy early_stop_NNNNN, jeśli
wystarcza miejsca, bez zmiany rolling/latest. Zwykły eksport końcowy step_00250.

### balance250-equal · geometria 1:1:1

`bash run_v04.sh balance250-equal` zachowuje wznowienie 125–250 i ustawienia
balance250-cov5, zmieniając skalowanie geometrii. W każdym kroku przebieg
PowerOPD liczy bez gradientu średnie C, V, K dla korelacji, wariancji
i kowariancji z całego batcha i wszystkich bloków. W przebiegu LINK
stosujemy wspólne współczynniki 1, C/V, C/K z dolnym ograniczeniem
każdej skali do 1e-8. Daje to równe wkłady do wartości LINK przy skalach
powyżej tego progu. Normy gradientów LINK/PowerOPD/SFT nadal mają cele
50/10/40 w blokach i embeddingu.

### D24 · porównanie trzech składników geometrii od Run15

**Var-50 uzyskał najwyższą średnią w D24 (2,36).** Wyprzedził Corr o 0,09
i Cov o 0,19. Względem Run15 zyskał po 0,12 punktu w obu turach. Najwięcej
zyskał w rolach i ekstrakcji, a stracił w matematyce i rozumowaniu.
Do dłuższego treningu D25 wybraliśmy Var. Wpływ samego replay SFT pozostaje
otwartym pytaniem.

#### Pytanie i protokół

Łodyga dała 1,85 dla balance-100 i 1,89 dla equal-250. Zmiana od kroku
126 objęła naraz składniki geometrii, proporcje norm, EMA i restart
optymalizatora. D24 sprawdza, który pojedynczy składnik geometrii
najlepiej współpracuje z replay SFT przy wspólnym budżecie treningowym.

Każdy wariant startował od Run15. W 50 krokach wykorzystano 3200 odpowiedzi
on-policy (64 na krok) i 400 rozmów replay (8 na krok). Seed 0, LR 5e-6,
warmup 5 kroków, następnie stały LR. Kolejność promptów i replay była
wspólna, generacje ucznia mogły się różnić. W blokach i embeddingu
docelowy udział norm gradientów wynosił 50% geometrii i 50% SFT, z EMA 0,8
aktualizowaną co krok. Pierwsza norma SFT ustalała skalę grupy. Głowica
i końcowa norma uczyły się tylko z SFT. Routery były zamrożone. PowerOPD
wyłączono. Nauczyciel dostarczał cele geometryczne i logp do monitorowania KL.

Po zwolnieniu GPU na riggu `bash run_geometry.sh` uruchamia wszystkie
warianty. Argument `corr`, `var` lub `cov` wybiera jeden trening.
W katalogu `runs/` każdy przebieg ma własny `metrics.jsonl` i eksport `step_00050`.

| Wariant | Katalog treningu |
|---|---|
| Corr | `link-v04-corr-sft50-20261227-003519` |
| Var | [`link-v04-var-sft50-20261227-003519`](https://forge.coreweave.com/wandb/adamo1139-no/poziomka-oprd-link/runs/lpda5wf3) |
| Cov | [`link-v04-cov-sft50-20261227-013714`](https://forge.coreweave.com/wandb/adamo1139-no/poziomka-oprd-link/runs/1eh13xep) |

#### Łodyga · trzy ewaluacje każdego checkpointu

Zakres obejmuje minimum i maksimum z trzech ocen tego samego checkpointu.
Każdy wariant D24 trenowaliśmy jeden raz. Rozrzut ocen nie mierzy
zmienności między niezależnymi treningami.

| Model | Średnia | Zakres | T1 | T2 | Polski | Puste tury |
|---|---:|---:|---:|---:|---:|---:|
| Run15 | 2,25 | 2,16–2,31 | 2,46 | 2,03 | 94% | 0 |
| v0.4 stałe wagi 100 | 2,27 | 2,00–2,42 | 2,53 | 2,02 | 91% | 0 |
| balance-100 | 1,85 | 1,79–1,89 | 2,10 | 1,59 | 93% | 0 |
| equal-250 | 1,89 | 1,87–1,91 | 2,04 | 1,74 | 94% | 0 |
| Corr-50 | 2,27 | 2,25–2,30 | **2,59** | 1,95 | 92% | 0 |
| Var-50 | **2,36** | 2,30–2,42 | 2,58 | **2,15** | 94% | 0 |
| Cov-50 | 2,17 | 2,12–2,25 | 2,28 | 2,05 | **96%** | 0 |

| Model | Piśmiennictwo | Role | Rozumowanie | Matematyka | Kod | Ekstrakcja | Ścisłe | Humanistyka |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Run15 | 3,12 | 3,52 | 2,05 | 1,72 | 0,95 | 0,93 | 2,50 | 3,20 |
| v0.4 stałe wagi 100 | 3,38 | 3,92 | 1,73 | 1,33 | 0,63 | 1,25 | 2,46 | 3,47 |
| balance-100 | 2,97 | 3,17 | 1,65 | 1,14 | 0,55 | 0,98 | 1,73 | 2,57 |
| equal-250 | 2,88 | 2,87 | 2,00 | 1,32 | 0,83 | 0,95 | 2,00 | 2,23 |
| Corr-50 | 3,13 | 3,80 | 1,90 | 1,13 | 0,88 | 1,60 | 2,42 | 3,33 |
| Var-50 | 3,38 | 4,08 | 1,78 | 1,37 | 1,12 | 1,43 | 2,30 | 3,42 |
| Cov-50 | 3,38 | 3,73 | 1,50 | 1,23 | 0,65 | 1,33 | 2,18 | 3,33 |
| Var-50 − Run15 | +0,26 | +0,56 | −0,27 | −0,35 | +0,17 | +0,50 | −0,20 | +0,22 |

Corr i Var różni zaledwie 0,01 w pierwszej turze. W drugiej Var prowadzi
o 0,20. Corr osiągnął najwyższą ekstrakcję (1,60). Wszystkie trzy warianty
ustępują Run15 w matematyce, rozumowaniu i naukach ścisłych. Najlepszy
wcześniejszy wynik 2,47 dla WC1000 + SFT20k pochodzi z procedury dwuetapowej
o innym budżecie.

#### Ewaluacja podczas treningu

KL i długości dotyczą 64 generacji na pomiar, a fixed NLL mierzymy na
stałych prefiksach 32 rozmów walidacyjnych. K1 i K3 to estymatory KL
na token. Limit odpowiedzi wynosił 256 tokenów.

| Wariant | Krok | K1 | K3 | KL sekwencji | Długość | Ucięte | Fixed NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Corr | 0 | 0,6504 | 0,6318 | 91,83 | 141,20 | 26,56% | 0,67079 |
| Corr | 25 | 0,6585 | 0,6708 | 86,56 | 131,45 | 25,00% | 0,67209 |
| Corr | 50 | 0,6487 | 0,6774 | 86,88 | 133,92 | 26,56% | 0,67729 |
| Var | 0 | 0,6756 | 0,6596 | 96,51 | 142,86 | 28,12% | 0,67079 |
| Var | 25 | 0,6479 | 0,6525 | 91,15 | 140,69 | 28,12% | 0,67104 |
| Var | 50 | 0,6206 | 0,6245 | 86,85 | 139,95 | 26,56% | 0,67743 |
| Cov | 0 | 0,6236 | 0,6224 | 90,37 | 144,91 | 26,56% | 0,67079 |
| Cov | 25 | 0,6505 | 0,5997 | 93,44 | 143,66 | 28,12% | 0,67271 |
| Cov | 50 | 0,6790 | 0,6677 | 87,58 | 128,98 | 23,44% | 0,68137 |

Tylko w Var oba estymatory KL na token spadały w kolejnych pomiarach.
Już w kroku 0 K1 dla identycznych wag różniło się o 0,0520 między Var
i Cov. To prawie tyle, ile wyniósł spadek K1 w Var (0,0550). W Cov
spadkowi KL sekwencji towarzyszyły krótsze odpowiedzi i wzrost K1.
Fixed NLL wzrosło we wszystkich wariantach, odpowiednio o 0,97%, 0,99%
i 1,58%. Różnica końcowego fixed NLL między Corr i Var wynosi tylko 0,00014.

#### Jak zmieniały się pozostałe składniki geometrii

Każdy wiersz pokazuje zmianę średniej z kroków 41–50 względem średniej
z kroków 1–10. W logach zachowano wszystkie metryki. Gradient LINK
pochodził tylko ze składnika wskazanego w pierwszej kolumnie.

| Składnik LINK | Strata Corr ↓ | Strata Var ↓ | Strata Cov ↓ | WC MSE ↓ | Stosunek śladów | Replay NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Corr | **−3,71%** | +20,27% | +13,84% | +2,59% | +5,90% | +0,22% |
| Var | +2,60% | **−31,12%** | −5,02% | −5,77% | −10,89% | −0,11% |
| Cov | +0,74% | −10,42% | **−12,49%** | −2,76% | −2,95% | +0,62% |

| Metryka | Corr · początek → koniec | Var · początek → koniec | Cov · początek → koniec |
|---|---:|---:|---:|
| `geo_corr` | 0,7705884 → 0,7419983 | 0,7715272 → 0,7915737 | 0,7700611 → 0,7757339 |
| `geo_var` | 0,2163091 → 0,2601513 | 0,2125810 → 0,1464177 | 0,2159962 → 0,1934830 |
| `geo_cov` | 0,0214416 → 0,0244085 | 0,0212575 → 0,0201913 | 0,0215285 → 0,0188388 |
| `white_conditional_mse` | 0,0007640 → 0,0007838 | 0,0007616 → 0,0007176 | 0,0007641 → 0,0007430 |
| `anchor_trace_ratio` | 2,0036681 → 2,1218318 | 1,9931922 → 1,7761491 | 2,0015168 → 1,9424309 |
| `replay_nll` | 0,6065211 → 0,6078743 | 0,6061341 → 0,6054471 | 0,6062949 → 0,6100596 |

Podczas optymalizacji Var i Cov obie te straty malały razem. W Corr
rosły obie. To obserwacja na zmieniających się odpowiedziach ucznia.
Do sprawdzenia hipotezy o konflikcie gradientów potrzebny jest pomiar
ich cosinusów na tych samych przykładach przy tych samych wagach.
Stosunek śladów równy 1 oznacza równość łącznej zmienności. D24 pozostawia
otwarte pytanie, jaki stosunek sprzyja jakości odpowiedzi.

#### Co mierzy Var

W [link_v3.py](link_v3.py) zamrożony adapter White Conditional rzutuje
stany na wspólne współrzędne kotwic. Dla każdej z 16 par warstw
[link_v4.py](link_v4.py) oblicza statystyki osobno w każdym
mikrobatchu. Niech $Z_S,Z_T\in\mathbb R^{N\times A}$ zawierają projekcje
$N$ ważnych tokenów odpowiedzi na $A$ kotwic. Dla $N>1$ odejmujemy
średnią każdej kolumny, otrzymując $X$. Dla jednego tokenu kod pomija
centrowanie. Wyniki uśredniamy po warstwach i ważymy liczbą tokenów
w mikrobatchu.

$$
C = X^\top X/N,\qquad t=\operatorname{tr}(C),\qquad
s_j=\sqrt{C_{jj}+10^{-8}}.
$$

- Corr minimalizuje 1 minus wygładzony cosinus między spłaszczonymi macierzami $X_S$ i $X_T$. Zachowuje informację o zgodności pozycji tokenów.
- Var dopasowuje odchylenia standardowe współrzędnych. Pełny wzór z kodu podano poniżej.
- Cov minimalizuje kwadrat normy Frobeniusa różnicy macierzy $C/(t+10^{-8})$, włącznie z przekątną. Normalizacja usuwa niemal cały wpływ wspólnego przeskalowania aktywacji.

$$
\mathcal L_{\mathrm{Var}} =
\frac{\lVert s_S-s_T\rVert_2^2}{t_T+10^{-6}}.
$$

Dla ustalonych projekcji permutacja wierszy jednej strony wewnątrz
mikrobatcha zachowuje Var i Cov. Corr na ogół się zmienia. Var zależy
od wyboru osi kotwic, więc wspólny obrót przestrzeni może zmienić wynik.

**Interpretacja Wassersteina.** Niech $D_M=\operatorname{diag}(s_M^2)$
dla $M\in\{S,T\}$. Dla wycentrowanych rozkładów Gaussa o diagonalnych
kowariancjach koszt kwadratowy sumuje się po niezależnych osiach.

$$
W_2^2\bigl(\mathcal N(0,D_S),\mathcal N(0,D_T)\bigr)
=\sum_j (s_{S,j}-s_{T,j})^2.
$$

To dokładnie licznik Var. Przybliżenie gaussowskie zachowuje tylko
wariancje poszczególnych osi. Równość dotyczy tych dwóch modeli
diagonalnych. Rzeczywiste aktywacje mogą mieć inne rozkłady i zależności.

**Kształt i skala.** Dla $r_M=\lVert s_M\rVert_2$, $u_M=s_M/r_M$
i $\rho=r_S/r_T$ rozwinięcie kwadratu daje również ze stabilizatorami

$$
\mathcal L_{\mathrm{Var}}
=\frac{r_T^2}{t_T+10^{-6}}
\left[(\rho-1)^2+2\rho(1-u_S^\top u_T)\right],
\qquad r_T^2=t_T+A\cdot10^{-8}.
$$

Pierwszy składnik mierzy różnicę całkowitej skali. Drugi mierzy różnicę
profilu odchyleń między kotwicami, z wagą zależną od skali. Po pominięciu
stabilizatorów dla dodatnich śladów mnożnik przed nawiasem wynosi 1,
a $\rho^2=t_S/t_T$. Średni stosunek śladów z logów nie wystarcza do
odtworzenia średnich wkładów obu składników.

#### Hipotezy i kolejne porównania

Var mógł zachować większą swobodę przypisania aktywacji do tokenów niż
Corr, a jednocześnie ograniczyć dryf skali pomijany przez Cov.
Druga możliwość jest taka, że Var najmniej utrudniał uczenie z replay.
D24 porównuje trzy kombinacje z SFT. Do oszacowania dodatkowej wartości
sygnału nauczyciela potrzebna jest kontrola z samym replay.

Po D25 proponujemy następujące próby z budżetem D24 i wspólnym zestawem ziaren losowych.

1. **Kontrola SFT.** Użyć tych samych 400 rozmów w tej samej kolejności, 50 kroków i LR 5e-6. Porównać Łodygę, obie tury i kategorie z Var-50.
2. **Osobno kształt i skala.** Porównać $1-u_S^\top u_T$ oraz $(\rho-1)^2$ przy tym samym udziale SFT. Wariant z $\log^2\rho$ symetrycznie karze skale odwrotne.
3. **Log Variance.** Sprawdzić średni kwadrat różnic logarytmów odchyleń $A^{-1}\sum_j(\log s_{S,j}-\log s_{T,j})^2$. Nadaje większe znaczenie błędom względnym. Sprawdzić wrażliwość na stabilizator dla osi o małej wariancji.
4. **Bures–Wasserstein.** Zachować skalę i uwzględnić zależności między kotwicami. Dla pełnych macierzy $B_M=C_M+10^{-8}I$ proponowany licznik ma postać

$$
d_B^2(B_S,B_T)=\operatorname{tr}\left(
B_S+B_T-2(B_T^{1/2}B_SB_T^{1/2})^{1/2}\right).
$$

Po zachowaniu tylko przekątnych i podzieleniu przez $t_T+10^{-6}$
otrzymujemy Var. Dla pełnych macierzy trzeba sprawdzić koszt obliczeń
i stabilność gradientów przy małych wartościach własnych.

### D25 · Var + SFT od Run15

D25 startuje od Run15. Po pięciu krokach rozgrzewki LR wynosi 1e-5
(Var-50 używał 5e-6). Przez 1000 kroków planujemy 64 000 odpowiedzi
i 8000 rozmów replay. Eval co 25, rolling co 50 z pominięciem stałego
checkpointu 500 i końcowego eksportu 1000. Trzy kopie z rezerwą 1 GiB
wymagają około 24,1 GiB.

Na riggu po zatrzymaniu serwerów ewaluacji można osobno uruchomić
`bash cleanup_d24.sh`. Skrypt publikuje trzy modele D24 w publicznych
repozytoriach RockTheBoat, sprawdza pliki na konkretnych rewizjach
i po weryfikacji wszystkich usuwa lokalne wagi D24.

`bash run_d25.sh` sprawdza miejsce i startuje wyłącznie trening D25.

[Trening D25](https://forge.coreweave.com/wandb/adamo1139-no/poziomka-oprd-link/runs/5csasonu) zakończył się po 1000 krokach.
Łodyga podaje średnią i zakres z trzech przebiegów. Var i stosunek śladów
uśredniamy po ostatnich 50 krokach przed pomiarem, włącznie z krokiem pomiaru.

| Krok | Łodyga | Zakres | T1 | T2 | Polski | Puste | fixed NLL | Var | Stosunek śladów |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 2,21 | 2,09–2,29 | 2,48 | 1,95 | 88% | 1 | 0,71262 | 0,01382 | 0,9965 |
| 1000 | 2,24 | 2,09–2,40 | 2,48 | 2,01 | 90% | 0 | 0,70354 | 0,01184 | 0,9945 |

Oba wyniki są bliskie Run15 (2,25), mimo zbliżenia stosunku śladów do 1.
Var-50 z D24 osiągnął 2,36 przy innym LR, więc porównanie nie izoluje
wpływu długości treningu. Publikacja obu eksportów przez
`python archive_d25.py --publish` pozostawia lokalne wagi na dysku.

### D26 · SimOPD od Run15

`bash run_simopd.sh smoke` wykonuje trzy kroki. Osobny trening
`bash run_simopd.sh train` startuje od Run15 na 150 kroków z LR 5e-6,
rozgrzewką 5 kroków, batchem 64 i ewaluacją co 25 kroków na 64 promptach.
Każdy tryb zapisuje własny końcowy eksport.

[SimOPD](https://github.com/adamo1139/simopd/tree/daa9c22088758d4e480b32c2a3352a945ca56f5a)
dopasowuje rozkłady podobieństw kosinusowych do sparowanych reprezentacji
w banku FIFO (2048 odpowiedzi, temperatura 0,1) przez KL od nauczyciela
do ucznia. Wyłączamy SFT i PowerOPD. Porównanie z Var-50 obejmie więc
również zmianę udziału SFT. Punkty odniesienia to Run15 i D24 Var-50.

[D26](https://forge.coreweave.com/wandb/adamo1139-no/poziomka-simopd/runs/m02g3jre)
zakończył się z SimLoss 0,02622, KL K1 0,86032 i 68,75% odpowiedzi uciętych
przy limicie 256 tokenów. Łodyga wykryła 9–14 pętli na 160 tur w przebiegu.

### D27 · SimOPD-150 po SFT 20k

[Trening PP8](https://forge.coreweave.com/wandb/adamo1139-no/poziomka-oprd-link/runs/f34zdh7f)
na 20 tys. rozmów Polskie Sprawy v8 (jakość 50, nothink) zakończył się
po 313 krokach z LR 1e-5, batchem 64 i zamrożonymi routerami.
Strata walidacyjna wyniosła 0,60907 na 128 przykładach.

| Model | Łodyga | Trzy przebiegi | T1 | T2 | Polski |
|---|---:|---|---:|---:|---:|
| D26 | 1,19 | 1,18 / 1,40 / 1,00 | 1,25 | 1,13 | 91% |
| D27 | 2,50 | 2,47 / 2,58 / 2,44 | 2,72 | 2,27 | 91% |
| v03 po SFT | 2,47 | 2,52 / 2,51 / 2,39 | 2,66 | 2,28 | 94% |

Różnica 0,03 jest mała względem rozrzutu. D27 zyskał względem v03 po SFT
po 0,50 w rolach i humanistyce, tracąc 0,23 w matematyce i 0,18 w kodzie.
Wynik późniejszej kontroli Run15 + SFT 20k opisuje D28.

### LINK v0.5 · pięć treningów po 200 kroków

Hipoteza do sprawdzenia. D24 Var-50 zmniejszył błąd odchyleń standardowych
o 31,12%, ale strata Corr wzrosła o 2,60% (ostatnie 10 wobec pierwszych 10
kroków). W D25 stosunek śladów był bliski 1 już w okolicy kroku 200.
Dalsza poprawa Var nie zapewniła przewagi w Łodydze.

#### Przejście sterowane wartością geo_var

Wszystkie warianty startują od Run15 z LR 1e-5 jak w D25, z rozgrzewką 5 kroków, bez
PowerOPD. W każdym bloku utrzymujemy 50% budżetu norm gradientów dla SFT
i 50% dla LINK. Początkowo cały udział LINK przypada Var.

Po każdej aktualizacji liczymy średnią kroczącą m z ostatnich 50 globalnych
wartości surowego geo_var, przed ważeniem strat. Pełne okno pozwala odnieść
progi bezpośrednio do raportu D25. Do jego wypełnienia pozostajemy przy Var.
Proponowany udział drugiej straty w budżecie LINK na kolejną aktualizację wynosi

`w = 0.75 * clamp((0.030 - m) / 0.010, 0, 1)`.

Var otrzymuje 1 − w. Przy wzroście błędu Var automatycznie odzyskuje udział.
Ten sam współczynnik obowiązuje we wszystkich blokach. Wagi odnoszą się do
norm gradientów przed zsumowaniem. Wymaga to osobnego pomiaru dla obu strat.
Logujemy m, w i zmierzone udziały. Corr i Cov mierzymy stale. Spectrum i BW liczymy tylko przy aktywnym drugim celu.

| Okno D25 | Średnia geo_var | Stosunek śladów | Hipotetyczny udział nowej straty w LINK |
|---|---:|---:|---:|
| 1–50 | 0,14762 | 1,767 | 0% |
| 51–100 | 0,04871 | 1,244 | 0% |
| 101–150 | 0,02329 | 1,027 | 50,3% |
| 151–200 | 0,01842 | 1,003 | 75% |

Progi są hipotezą na podstawie D25 przy LR 1e-5. Tabela pokazuje działanie
reguły na historycznych oknach. Dokładny moment pierwszego przejścia wymaga
logów z każdego kroku. Po zmianie celu trajektoria może się zmienić.

#### Nocna kolejka

Na riggu z wolnymi ośmioma GPU i aktywnymi poświadczeniami HF i W&B
uruchomić `bash run_v05.sh`. Każdy wariant ma seed 0, batch 64 odpowiedzi,
8 rozmów replay i ewaluację co 25 kroków. Kolejność wariantów jest stała.

| Wariant | Drugi cel |
|---|---|
| spectrum | Suma kwadratów różnic pierwiastków z unormowanych wartości własnych kowariancji |
| corr | Jeden minus kosinus między wycentrowanymi projekcjami sparowanych tokenów |
| cov | Kwadrat normy Frobeniusa różnicy kowariancji podzielonych przez ich ślady |
| bw | Kwadrat odległości Buresa–Wassersteina pełnych kowariancji podzielony przez ślad nauczyciela ze stabilizatorem |
| var | Kontrola pozostaje przy samym Var i replay |

Dla BW dodajemy do obu macierzy 1e-8 I. Macierze dla BW i Spectrum powstają
w FP64. Po aktywacji drugiego celu liczymy osobny przebieg wsteczny dla tych
samych odpowiedzi. Pole `var_mean` uwzględnia bieżący krok, `secondary_target`
korzysta z poprzedniego okna. Porównujemy `grad_share_var`, `grad_share_aux`
i `grad_share_sft`. EMA 0,8 wygładza normy, więc udziały mogą odbiegać od celu.
Jeśli drugi cel nigdy się nie włączy, taki przebieg stanowi powtórzenie kontroli.

Jedyny eksport to `step_00200`. Skrypt publikuje każdy model w publicznym
repozytorium `RockTheBoat/poziomka-instruct-OPRD-Link-v05-<wariant>-200`.
Po weryfikacji rewizji, plików i SHA-256 usuwa lokalne wagi i znacznik
kompletności. Zostają metryki, konfiguracja i potwierdzenie publikacji.
W razie błędu publikacji ponawia próbę po 30, 120 i 300 sekundach.
Kolejka przechodzi do następnego wariantu po błędzie, sprawdzając miejsce
przed każdym treningiem. Obowiązują warunki zatrzymania v0.4 z mnożnikiem
fixed NLL 3. Ponowne wywołanie pomija opublikowane modele, ponawia zaległe
publikacje i uruchamia przerwane treningi od Run15, zachowując stare logi.

#### Wyniki v0.5 i jeden dłuższy trening Cov

Wszystkie cztery dodatkowe cele były aktywne przez 76 kroków od kroku
125 włącznie. Stosunek śladów i udział drugiego celu w sumie norm gradientów
pochodzą z kroków 176–200. Fixed NLL pochodzi z ewaluacji na kroku 200.
Łodyga obejmuje po trzy przebiegi ewaluacji jednego treningu na wariant.

| Wariant | Łodyga | Zakres | T2 | Fixed NLL | Stosunek śladów | Drugi cel |
|---|---:|---|---:|---:|---:|---:|
| Cov | 2,22 | 2,08–2,31 | 1,97 | 0,72167 | 1,1140 | 20,28% |
| Spectrum | 2,05 | 1,95–2,12 | 1,80 | 0,71639 | 1,0966 | 22,74% |
| BW | 2,04 | 1,98–2,08 | 1,72 | 0,72606 | 0,9784 | 36,70% |
| Var | 2,04 | 1,97–2,14 | 1,86 | 0,72273 | 0,9989 | 0% |
| Corr | 2,01 | 1,98–2,07 | 1,69 | 0,72269 | 1,1315 | 9,33% |

Corr osiągnął najwyższy stosunek śladów i najniższą średnią Łodygi.
Sam stosunek śladów słabo uzasadnia wymuszanie większej skali.
Cov zakończył z najniższą stratą geo_cov (0,01585) i najlepszą T2 w v0.5,
choć wynik T2 Run15 wynosił 2,03. Najniższy fixed NLL uzyskał Spectrum.

#### Kontynuacja Cov-200 do kroku 400

`bash run_cov400.sh` sprawdza SHA-256 lokalnych wag z `eval-v05/cov`
względem potwierdzenia publikacji i korzysta z logów `runs/link-v05-cov-200`.
Po ewaluacji kroku 200 wykonuje aktualizacje 201–400. Odtwarza pozycje
promptów i replay, bazę early stop, okno 50 wartości Var oraz EMA, skale
i wagi balansowania bloków z zapisanych norm. W kroku 201 spodziewamy się
około 35,7% udziału Cov w budżecie LINK na podstawie średniej 0,025238.

Eksport nie zawiera momentów AdamW, wag głównych FP32 ani stanu RNG.
Optymalizator startuje od nowa z pięcioma krokami rozgrzewki do 1e-5.
Ewaluacja co 25 kroków, jedyny zapis na kroku 400 zostaje lokalnie.

Cov-400 zakończył się z fixed NLL 0,72005, K1 0,7340, K3 0,7249,
28,13% uciętych i 0% pustych odpowiedzi. Łodyga 2,25 (2,27 / 2,22 / 2,26),
T1 2,67 i T2 1,84. Względem Cov-200 pierwsza tura zyskała 0,22,
a druga straciła 0,13. Sam wynik nie wyjaśnia przyczyny spadku T2.

### Wieloturowe SFT z dłuższym kontekstem

`bash run_multiturn.sh prepare` losuje 20 000 rozmów i 128 walidacyjnych
z Polskich Spraw v8 (jakosc >= 50, thinking off, seed 221). Po opcjonalnej
wiadomości systemowej wymagamy minimum dwóch pełnych par user/assistant.
Cała rozmowa z szablonem musi zmieścić się w 4096 tokenach. Nadzorujemy
wszystkie odpowiedzi asystenta. Manifest pokazuje rozkład liczby tur,
liczbę rozmów powyżej 2048 tokenów i najdłuższą sekwencję w każdym podziale.

`bash run_multiturn.sh smoke` sprawdza najdłuższe przykłady na PP8.
`bash run_multiturn.sh train` wykonuje jedną epokę z zapisem tylko na końcu.
Domyślny model to Run15, można ustawić SFT_MODEL. SFT_LIMIT zmienia limit
i katalog danych, więc musi mieć tę samą wartość przy każdym wywołaniu.
Oryginalny zbiór D22 pozostaje do kontroli Run15 + SFT20k. Nowy wariant
zmienia jednocześnie dobór rozmów i limit długości. Jego walidacja obejmuje
inne przykłady, więc wartości NLL nie są bezpośrednio porównywalne z D22.

### D28 · Run15 + oryginalne SFT 20k

[Przebieg PP8](https://forge.coreweave.com/wandb/adamo1139-no/poziomka-oprd-link/runs/99wn8zzi)
zakończył 313 kroków na danych D22, LR 1e-5, limit 2048, zamrożone routery.
Eval loss 0,60848 na 71 368 targetach. Łodyga 2,58 (2,54 / 2,75 / 2,43),
T1 2,87, T2 2,28, PL 91%, zero pustych tur. Względem Run15 zysk 0,33.
Trzy pomiary jednego checkpointu nie wykazały dodatkowej przewagi ścieżek
WC1000 + SFT (2,47) i SimOPD150 + SFT (2,50). Porównanie nie izoluje
wpływu maskowania, jakości, LR ani kolejnego przejścia po podzbiorze v8.

### D29 · Audyt danych D28 i pauza w OPRD-Link

[Wyniki train i val](audit_d28.json) można odtworzyć z katalogu D22.

```bash
python audit_d28.py /media/nvme_2tb/maked/poziomka_link/data/d22-v8-jakosc50-off-20k
```

Odtworzono próbkę z lokalnych plików v8 jakosc50, listy wykluczeń 2k
i tokenizera Run15 z szablonem v13, seed 221. Po usunięciu dodanego później
pola turns oba pliki mają identyczne SHA-256 jak w manifeście D28.
W trakcie doboru 20 000 + 128 rozmów odpadło 459 zbyt długich kandydatów
(2,23% sprawdzonych długości). To oszacowanie dla próbki.

Train ma 6 / 71 / 19 212 / 2 / 709 rozmów z odpowiednio 1–5 odpowiedziami.
Mediana długości 529 tokenów, p90 1434, p99 1922. Powyżej 1024 jest 4955.
Średnia jakosc.ocena 61,63, mediana 61,4, p90 70,9. To oceny rozmów.
Maska obejmuje wyłącznie treści asystenta wraz ze znacznikami trybu OFF
i końca odpowiedzi (11 859 086 z 14 295 622 tokenów).

| Tura | Liczba | Prefiks p50 | Prefiks p90 | Nadzorowane tokeny | Odpowiedzi Minitrona |
|---|---:|---:|---:|---:|---:|
| 1 | 20000 | 38 | 61 | 3955502 | 11453 |
| 2 | 19994 | 210 | 539 | 3737895 | 19733 |
| 3 | 19923 | 378 | 990 | 3953638 | 19674 |
| 4 | 711 | 474 | 1014 | 105023 | 711 |
| 5 | 709 | 620 | 1393 | 107028 | 709 |

Prefiks to liczba tokenów przed pierwszym targetem tury, łącznie z nagłówkiem.
Pochodzenie według meta.turn_models, obie wersje Minitrona 7B łącznie,
6 pierwszych odpowiedzi bez pełnej informacji. T2+ to 66,65% targetów.
Minitron odpowiada za 98,58% targetów T2+. Filtr wieloturowości zmieniłby
zaledwie 6 rozmów. Krótkie historie i mała różnorodność generatorów
są cechami próbki. Ich wpływ na wynik T2 wymagałby odrębnej kontroli.
Prace nad LINK wstrzymane po audycie. Jakość bazy pozostaje hipotezą.

### D30 · Ablacje SFT na Run15

Po zakończeniu serwowania D28 uruchom w katalogu repo na riggu.

```bash
PY=/media/nvme_2tb/maked/poziomka_oprd_bridge/.venv-train/bin/python
export HF_XET_CACHE=/media/nvme_2tb/maked/poziomka_link/hf-cache/xet
"$PY" -u archive_d28.py --publish --cleanup && bash run_d30.sh
```

Publikacja publiczna RockTheBoat/poziomka-instruct-Run15-SFT20k.
Po weryfikacji rewizji i SHA-256 usuwamy lokalne wagi D28 z kroków
313 i rolling 300. Każdy końcowy checkpoint D30 trafia do publicznego
`RockTheBoat/poziomka-instruct-Run15-D30-{user,bias,sft10k,lr15}`.
Po kontroli plików i SHA-256 na HF kolejka usuwa lokalne wagi, zachowuje
logi i published.json z adresem rewizji, po czym zaczyna kolejny trening.
Domyślnie kolejka uruchamia user i bias. Warianty sft10k i lr15 wymagają jawnego wskazania.
Po błędzie publikacji uruchom ponownie `bash run_d30.sh`. Kolejka obsłuży istniejące eksporty bez powtarzania treningu. Od początku Run15, ta sama
kolejność D22, maksymalnie jedna epoka, PP8, limit 2048, AdamW, rozgrzewka 5 aktualizacji,
zamrożone macierze routerów poza wariantem bias. Wariant sft10k bierze pierwsze 9984 rozmowy D28 (156 pełnych
batchy). Wariant lr15 przejmuje z Run15 tylko szczytowy LR. Zachowuje
rozgrzewkę D28 i nadzór wyłącznie na odpowiedziach asystenta.

| Nazwa | Batch | LR | Role w loss treningowym | Kroki |
|---|---:|---:|---|---:|
| D28 (kontrola) | 64 | 1e-5 | asystent | 313 |
| user | 64 | 1e-5 | użytkownik i asystent | 313 |
| bias | 64 | 1e-5 | asystent | 313 |
| sft10k | 64 | 1e-5 | asystent | 156 |
| lr15 | 64 | 1.03e-4 | asystent | 313 |

Maska user zgodna z szablonem v13 na 20 000 rozmów, dodatkowe 1 619 155
tokenów łącznie z końcami wiadomości. CE uśredniamy po wszystkich targetach
w batchu. Walidacja zawsze na 71 368 tokenach asystenta. Porównujemy także
Łodygę przy tym samym samplerze co D28, osobno T1 i T2.

[Wariant user](https://huggingface.co/RockTheBoat/poziomka-instruct-Run15-D30-user/tree/05d675511ebdab907de24a61b7ead4704e44b742)
(W&B r2q4kza4) uzyskał walidacyjne CE 0,60819 wobec 0,60848 dla D28.
Różnica 0,00029 nie przesądza o jakości rozmów.

Po zakończeniu user uruchom samo `bash run_d30.sh bias`. Start z Run15,
AdamW trenuje również macierze routerów z LR 1e-5. Dodatkowo aktualizujemy
`expert_bias` po każdym
kroku z szybkością 1e-3. Każda warstwa odejmuje średnią od znaku różnicy
między średnim obciążeniem a liczbą przypisań eksperta. Liczymy wszystkie
rzeczywiste tokeny treningowe raz, pomijając padding, walidację i ponowne
obliczenia przy backward. W&B raportuje `router_bias_rms`,
`router_peak_over_mean` i `router_unused_per_layer`. Przed publikacją
sprawdzamy obecność niezerowych biasów we wszystkich 15 warstwach MoE.

W D30-bias metryka `router_weight_delta_min` mierzy najmniejszą normę zmiany
macierzy routera po kroku AdamW. Jeśli w pierwszym kroku któraś macierz
się nie zmieni, trening zostanie zatrzymany.
