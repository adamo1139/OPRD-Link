"""Fixed Polish prompts and short reference continuations for transfer probes."""

from common import render_prompt_ids


def pairs():
    names = [
        "Anna",
        "Beata",
        "Celina",
        "Dorota",
        "Ewa",
        "Filip",
        "Gabriel",
        "Henryk",
        "Irena",
        "Jan",
        "Kamil",
        "Leon",
    ]
    days = "poniedziałek wtorek środa czwartek piątek sobota niedziela".split()
    for i in range(12):
        a, b = i + 3, 17 - i
        yield (
            "math",
            f"Ile wynosi {a} razy {b} plus {a}?",
            f"Wyłączam wspólny czynnik. {a} × ({b} + 1) = {a * (b + 1)}.",
        )
        yield (
            "math",
            f"Rozwiąż {a}x + {b} = {a * a + b}.",
            f"Po odjęciu {b} mamy {a}x = {a * a}, więc x = {a}.",
        )
        yield (
            "math",
            f"Trójkąt ma podstawę {2 * a} cm i wysokość {b} cm. Oblicz pole.",
            f"Pole wynosi {2 * a} × {b} / 2 = {a * b} cm².",
        )
        yield (
            "math",
            f"Cena {100 * a} zł spadła o {b}%. Ile teraz wynosi?",
            f"Obniżka to {a * b} zł. Nowa cena wynosi {a * (100 - b)} zł.",
        )
        x, y, z = [names[(i + j) % 12] for j in range(3)]
        yield (
            "logic",
            f"{x} stoi przed osobą o imieniu {y}, a {y} przed osobą o imieniu {z}. Kto z tej trójki stoi na końcu?",
            f"{z}. Kolejność to {x}, {y}, {z}.",
        )
        yield (
            "logic",
            f"Dziś jest {days[i % 7]}. Podaj dzień tygodnia za {a} dni.",
            f"Po przesunięciu o {a} dni wypada {days[(i + a) % 7]}.",
        )
        yield (
            "logic",
            f"Na mecie jest {a + b} osób. Przed tobą jest {a} osób. Ile jest za tobą?",
            f"Za mną jest {a + b} − {a} − 1 = {b - 1} osób.",
        )
        yield (
            "logic",
            f"W pudełku są kule w {a} kolorach, po {b} każdego koloru. Ile trzeba wyjąć bez zwracania, aby mieć pewność powtórzenia koloru?",
            f"Minimum to {a + 1}. Pierwsze {a} kul może mieć różne kolory, kolejna musi powtórzyć kolor.",
        )
        for prompt, expr in [
            (
                f"wybiera z listy xs wielokrotności {a}",
                f"[x for x in xs if x % {a} == 0]",
            ),
            (f"zwraca sumę pierwszych {b} elementów listy xs", f"sum(xs[:{b}])"),
            (f"zwraca listę potęg stopnia {a} liczb z xs", f"[x ** {a} for x in xs]"),
            (f"zwraca kopię listy xs bez ostatnich {a} elementów", f"xs[:-{a}]"),
        ]:
            yield (
                "code",
                f"Napisz funkcję f w Pythonie, która {prompt}.",
                f"```python\ndef f(xs):\n    return {expr}\n```",
            )
        for prompt, answer in [
            (
                f"Poproś o zmianę godziny spotkania z {b}:00 na {b + 1}:00.",
                f"Czy możemy przesunąć spotkanie z {b}:00 na {b + 1}:00? Daj proszę znać, czy ta godzina Ci odpowiada.",
            ),
            (
                f"Napisz krótki komunikat o zamknięciu biblioteki {a} marca.",
                f"Informujemy, że {a} marca biblioteka będzie zamknięta. Przepraszamy za utrudnienia.",
            ),
            (
                f"Zaproś znajomych na spacer {a} maja o {b}:00.",
                f"Chodźmy razem na spacer {a} maja o {b}:00! Kto ma ochotę dołączyć?",
            ),
            (
                f"Przypomnij zespołowi o terminie wysłania raportu do {a} czerwca.",
                f"Cześć! Przypominam, że na wysłanie raportu mamy czas do {a} czerwca. Dzięki za terminowość!",
            ),
        ]:
            yield "chat", prompt, answer


def additional(tok):
    for i, (name, p, a) in enumerate(pairs()):
        ids = render_prompt_ids(tok, [dict(role="user", content=p)], False)
        yield (
            ("dev" if i < 128 else "test"),
            name,
            dict(start=len(ids), ids=ids + tok.encode(a, add_special_tokens=False)),
        )
