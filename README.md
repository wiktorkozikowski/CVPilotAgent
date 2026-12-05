# CVPilotAgent

Agent, który pomaga szukać pracy. Z rozmowy buduje profil kandydata,
przegląda bazę prawdziwych ofert (justjoin.it, rocketjobs.pl) i pokazuje te
najlepiej dopasowane, z oceną i powodem przy każdej. Projekt na kurs
**Designing LLM/VLM Agents**.

- [Project Brief](#project-brief)
- [Jak to działa](#jak-to-działa)
- [Jak przetestować (dla prowadzącego)](#jak-przetestować-dla-prowadzącego)
- [Uruchomienie lokalne](#uruchomienie-lokalne)
- [Struktura projektu](#struktura-projektu)
- [Serwer](#serwer)
- [Konto i hasło](#konto-i-hasło)
- [Testy i polecenia](#testy-i-polecenia)
- [Zasady kursu](#zasady-kursu)

## Project Brief

- **Project title:** CVPilotAgent, agent dopasowujący oferty pracy do profilu
  kandydata.
- **Intended user:** osoba szukająca pracy, np. junior analityk lub developer.
- **Problem and primary task:** użytkownik opisuje w rozmowie swoje
  doświadczenie i umiejętności; model zapisuje z tego profil (JSON). Agent
  przeszukuje bazę kilkuset prawdziwych ofert i pokazuje najlepiej dopasowane,
  posortowane wg oceny, z uzasadnieniem.
- **Why an agent is appropriate:** następny krok zależy od wyników
  poprzednich: których pól profilu brakuje, ile ofert znaleziono, jakie
  wymagania ma konkretna oferta, czy warto zawęzić wyszukiwanie.
- **Data:** `data/offers_sample_*.json` (prawdziwe oferty, opis pochodzenia
  w [data/offers_data_source.md](data/offers_data_source.md)),
  `data/profiles/` (przykładowe profile, fikcyjne). Profile tworzone
  w aplikacji nie trafiają do repozytorium.
- **Tools:** odczyt bazy ofert: `szukaj_ofert` (ranking dla profilu),
  `przeszukaj_oferty` (własne zapytanie i filtry), `pokaz_oferte`,
  `porownaj_z_profilem`, `wybierz_oferty`; ocena kandydatów: `ocen_oferty`
  (0–10, po 8 ofert w wywołaniu); profil: `zapisz_pola_profilu`,
  `pobierz_profil`, `zatwierdz_profil`; lista wybranych: `dodaj_do_listy`
  (odwracalny zapis) i `usun_z_listy` (wymaga potwierdzenia użytkownika).
  Każde narzędzie waliduje argumenty w kodzie (Pydantic). Część narzędzi jest
  też w serwerze MCP (`agent_project.mcp_server`), bez usuwania
  i zatwierdzania.
- **Status:** działa budowanie profilu w rozmowie, wyszukiwanie z oceną
  modelu, lista wybranych ofert, logowanie, indeks wektorowy z godzinną
  aktualizacją i wdrożenie na serwer (systemd + Caddy). Poza zakresem:
  generowanie CV i wysyłka zgłoszeń.
- **Evidence:** `evidence/live_*.jsonl` to przebiegi z prawdziwym modelem
  (`uv run python -m agent_project.demo_runs`), `flow_trace.jsonl`
  i `confirmation_trace.jsonl` to przebiegi z mockiem, `diagram.md` pokazuje,
  co kontroluje model, a co aplikacja.
- **Planned visual input:** brak.
- **Success criteria:** dla przykładowego profilu oferty są uporządkowane
  według dopasowania, oferty innego poziomu (np. senior dla juniora) i bez
  wspólnych umiejętności nie pojawiają się. Testy przechodzą bez połączenia
  z modelem.
- **Non-goals and safety boundaries:** agent nie wysyła CV ani nie odpowiada
  na oferty. Profil zapisuje się i oferta znika z listy tylko po kliknięciu
  użytkownika. Nowe oferty są pobierane z serwisów tylko za ich pisemną zgodą
  (`OFFER_UPDATE_WRITTEN_CONSENT`). Ślady nie zawierają kluczy ani danych
  kontaktowych.

## Jak to działa

Cały projekt to jedna aplikacja w jednym procesie: strona z logowaniem,
pętla agenta, baza ofert z indeksem wektorowym i lokalny model do
wektoryzacji (fastembed). Model językowy to `google/gemma-4-26b-a4b-it`
przez OpenRouter.

```
przeglądarka ──HTTPS / tunel SSH──► agent_project.web (127.0.0.1:8000)
                                   ├─ logowanie (jedno konto, var/account.json)
                                   ├─ agent ──► OpenRouter (gemma)
                                   │    └─ narzędzia: szukaj_ofert, przeszukaj_oferty,
                                   │       pokaz_oferte, porownaj_z_profilem, wybierz_oferty
                                   └─ baza ofert w pamięci (var/index, fastembed)
offer-update.timer (co godzinę) ──► offer_server.update ──► var/store, var/index
```

**Wyszukiwanie** (przycisk „Szukaj ofert”) ma dwa etapy:

1. **Kandydaci z kodu.** Ranking liczy dopasowanie całej bazy do profilu
   (podobieństwo treści, stanowisko, umiejętności, lokalizacja) i wybiera
   40 najlepszych ofert. Oferty innego poziomu niż profil odpadają już tutaj.
2. **Ocena modelu** (`agent_project/judge.py`). Model ocenia każdego
   kandydata osobno w skali 0–10, po 8 ofert w jednym wywołaniu, na pełnych
   wymaganiach oferty, poziomie z ogłoszenia i wymaganych latach
   doświadczenia. Skala jest stała (7–8: „stanowisko pasuje, ma większość
   kluczowych wymagań”, 9–10: „prawie wszystkie”, 0–3: „inny zawód albo
   brakuje większości wymagań”). Oferty, których model nie ocenił, dostają
   drugą szansę w kolejnym wywołaniu.

Tabela pokazuje tyle najlepszych ofert, ile chcesz (np. top 10), z wynikiem
0–1: w 80% to ocena modelu (8/10 daje 0,64), w 20% wynik rankingu, który
rozstrzyga też remisy. Mały model wybierający z długiej listy ocenia głównie
po tytułach; ocena każdej oferty osobno, w małych porcjach, jest dużo
trafniejsza. Szczegóły bazy, wektoryzacji i aktualizacji ofert:
[docs/baza-ofert.md](docs/baza-ofert.md).

**Interfejs:**

- **Profil w rozmowie.** Opowiadasz o sobie zwykłym tekstem, a model pyta
  o brakujące pola. Profil zapisuje się dopiero po kliknięciu „Zatwierdź
  profil”; sam model nie może go zapisać. W rozmowie model może też
  przeglądać bazę ofert (np. „jakie są oferty z Power BI w Krakowie?”).
- **Szukaj ofert.** Tabela z wynikiem i powodem przy każdej ofercie. Pod
  tabelą jest przebieg każdego wywołania modelu i ścieżka do śladu
  w `traces/`.
- **Lista wybranych.** Każdy profil ma własną listę
  (`data/shortlists/<id>.json`). Usunięcie oferty wymaga potwierdzenia
  w oknie przeglądarki.

**Limity każdego uruchomienia:** najwyżej 24 kroki modelu (`MAX_STEPS`)
i 0,10 USD (`MAX_RUN_COST_USD`, oba w `agent.py`). Ocena kandydatów to 5–7
wywołań i ten sam limit kosztu. Kilka niezależnych narzędzi, o które model
prosi w jednej odpowiedzi, wykonuje się w jednym kroku. Uwaga: 24 kroki to
więcej niż limit kursu (12) — rozmowa o profilu z przeglądaniem bazy
potrzebowała więcej kroków.

## Jak przetestować (dla prowadzącego)

Scenariusz na ok. 5 minut, po zalogowaniu:

1. **Wczytaj profil przykładowy** „Jan Przykładowy” (Python/SQL, Warszawa)
   z listy zapisanych profili (przycisk „Wczytaj”) albo utwórz nowy
   w rozmowie, np.:
   *„Jestem Anna, mieszkam w Krakowie, szukam pracy jako junior data analyst,
   znam SQL, Excel i Power BI, angielski B2.”* Model dopyta o brakujące pola;
   na koniec kliknij „Zatwierdź profil”.
2. **Kliknij „Szukaj ofert”** (np. top 10). Każda oferta ma wynik 0–1
   i powód; przy profilu junior nie ma ofert senior. Pod tabelą rozwiń przebieg wywołań modelu.
3. **Zapytaj w rozmowie o bazę**, np. *„Pokaż oferty z Power BI
   w Krakowie”* albo *„Porównaj ofertę X z moim profilem”* — agent sam
   wybiera narzędzia (`przeszukaj_oferty`, `pokaz_oferte`,
   `porownaj_z_profilem`).
4. **Dodaj ofertę do listy wybranych i usuń ją** — usunięcie wymaga
   potwierdzenia w przeglądarce.
5. Bez modelu: `uv run pytest` (150 testów, mock zamiast LLM).

## Uruchomienie lokalne

Wymagania: Python 3.12+, [uv](https://docs.astral.sh/uv/), klucz OpenRouter.

```bash
uv sync --locked
cp .env.example .env                     # wpisz OPENROUTER_API_KEY
uv run python -m offer_server.update --seed data/offers_sample_justjoin.json data/offers_sample_rocketjobs.json
uv run python -m agent_project.auth      # konto do logowania (hasło min. 10 znaków)
uv run python -m agent_project.web
```

Na Windows wystarczy `powershell -ExecutionPolicy Bypass -File start.ps1`:
sam zbuduje indeks i poprosi o konto, jeśli ich brakuje. Potem otwórz
http://127.0.0.1:8000 i zaloguj się. Pierwsze budowanie indeksu pobiera model
do wektoryzacji (ok. 240 MB) do `var/models_cache/` i trwa kilka minut.

Plik `.env` zawiera klucz OpenRouter: nie commituj go i nie wpisuj klucza do
kodu, śladów ani raportów.

## Struktura projektu

```
src/agent_project/      aplikacja i agent
  web.py                serwer strony, logowanie, wyszukiwanie, API dla interfejsu
  agent.py              pętla agenta, narzędzia bazy ofert, prompty, limity
  judge.py              ocena kandydatów przez model (0–10, po 8 ofert)
  profile_tools.py      budowanie profilu w rozmowie (szkic, walidacja, zatwierdzenie)
  offer_db.py           dostęp agenta do indeksu ofert (wyszukiwanie, filtry, szczegóły)
  models.py             modele danych (Pydantic) i wczytywanie JSON
  auth.py               jedno konto, scrypt, sesje, blokada po złych hasłach
  llm.py, tracing.py    klient OpenRouter, mock do testów, zapis śladów
  matching.py           prosty ranking dla danych testowych (job_offers.json)
  shortlist.py, profiles.py   lista wybranych ofert i pliki profili
  mcp_server.py         te same narzędzia przez MCP
  demo_runs.py          przebiegi z prawdziwym modelem do evidence/
  fetch_offers.py       pobranie próbek ofert (tak powstały data/offers_sample_*)
  static/               strona (index.html) i logowanie (login.html)
src/offer_server/       baza ofert
  update.py             godzinna aktualizacja: pobranie, czyszczenie, indeks
  scrape.py             czytanie sitemap i stron ofert
  documents.py          czyszczenie ofert i dzielenie na fragmenty
  embedder.py, index.py wektoryzacja (fastembed) i indeks wektorowy (numpy)
  ranking.py            ranking ofert dla profilu (treść, tytuł, umiejętności, poziom)
  holder.py             podmiana indeksu w działającej aplikacji
tests/                  testy (pytest), bez sieci i bez modelu
deploy/                 usługi systemd, timer aktualizacji, Caddy
docs/baza-ofert.md      szczegóły bazy, wyszukiwania i aktualizacji
evidence/               ślady przebiegów do oddania
data/                   próbki ofert, profile przykładowe, dane testowe
```

Poza Gitem: `var/` (baza, indeks, model, konto), `traces/` (ślady
uruchomień), `.env`.

## Serwer

Pliki w `deploy/` zakładają repozytorium sklonowane do
`/home/ubuntu/server/CVpilot` i użytkownika `ubuntu`. Na innej maszynie zmień
ścieżki i użytkownika.

### Pierwsza instalacja

```bash
cd ~/server/CVpilot && git pull && uv sync --locked --no-dev
sudo cp deploy/cvpilot.env.example /etc/cvpilot.env
sudo nano /etc/cvpilot.env && sudo chmod 600 /etc/cvpilot.env   # klucz OpenRouter
.venv/bin/python -m agent_project.auth                          # konto
sudo cp deploy/cvpilot.service deploy/offer-update.service deploy/offer-update.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl start offer-update          # pierwsza baza i indeks; postęp: journalctl -u offer-update -f
sudo systemctl enable --now cvpilot offer-update.timer
journalctl -u cvpilot -f                   # logi aplikacji
```

### Połączenie

Aplikacja słucha tylko na `127.0.0.1:8000`; portu 8000 nie otwiera się
w zaporze, bo bez szyfrowania hasło szłoby przez sieć jawnie.

**Tunel SSH (bez domeny).** Na swoim komputerze:

```bash
ssh -L 8000:127.0.0.1:8000 ubuntu@ADRES_SERWERA
```

i w przeglądarce http://127.0.0.1:8000. Tunel działa, dopóki okno jest
otwarte.

**Domena z HTTPS.** Caddy wystawia aplikację do internetu i sam zdobywa
certyfikat. Skopiuj `deploy/Caddyfile.example` do `/etc/caddy/Caddyfile`,
wpisz swoją domenę (rekord DNS musi wskazywać na serwer), otwórz porty 80
i 443 i uruchom `sudo systemctl reload caddy`. Bez własnej domeny można
użyć adresu `ADRES-IP.sslip.io` (np. `203-0-113-5.sslip.io`), który zawsze
wskazuje na podany adres IP.

### Aktualizacja

```bash
cd ~/server/CVpilot && git pull && uv sync --locked --no-dev && sudo systemctl restart cvpilot
git log --oneline -1 && systemctl status cvpilot   # wersja i stan aplikacji
```

- `git pull` pobiera tylko gałąź, na której jest serwer
  (`git branch --show-current`).
- Profile i listy wybranych utworzone na serwerze są poza Gitem i zostają.
- Restart kończy sesje, więc po nim trzeba się zalogować ponownie.

## Konto i hasło

Konto jest jedno i nie da się zarejestrować przez stronę. Zakłada się je na
maszynie z aplikacją; ta sama komenda ustawia nowe hasło:

```bash
uv run python -m agent_project.auth      # lokalnie
cd ~/server/CVpilot && .venv/bin/python -m agent_project.auth && sudo systemctl restart cvpilot   # na serwerze
```

W `var/account.json` zapisuje się tylko skrót hasła (scrypt). Sesja trwa
12 h i kończy się przy restarcie aplikacji. Po 5 złych hasłach z rzędu
logowanie jest zablokowane na 15 minut. Ciasteczko sesji ma `HttpOnly`,
`SameSite=Strict` i `Secure`, a zapytania z innych stron są odrzucane.

## Testy i polecenia

```bash
uv run pytest
uv run ruff check .
uv run python -m agent_project.demo_runs   # przebiegi z prawdziwym modelem do evidence/
uv run python -m agent_project.mcp_server  # serwer MCP z narzędziami agenta
```

Testy nie łączą się z modelem i nie pobierają modelu do wektoryzacji: indeks
budują z `HashingEmbedder`, a aplikację uruchamiają bez logowania
(`auth=None`), czego `main()` nie dopuszcza. Pliki `data/job_offers.json`
(24 fikcyjne oferty) i `data/profile.json` służą testom, przebiegom
demonstracyjnym i serwerowi MCP bez indeksu.

## Zasady kursu

- One model for all live work: `google/gemma-4-26b-a4b-it`.
- USD 2 per key for the whole course, enforced by OpenRouter.
- In your own code: at most 12 model steps and USD 0.10 per agent run.

Praca z modelem kursu:

- The model usually requests one tool call per turn. Tell it in the system
  prompt that independent calls may be requested together.
- For typed output, offer one tool whose parameters are your Pydantic schema
  and validate its arguments. Keep `tool_choice` at its default, `"auto"`,
  and give lists a maximum length.
- Results vary between identical runs. Run your fixed evaluation set at least
  three times and report the worst run as well as the average.
- A typical agent run costs well under USD 0.01. Use the mock client in tests.
- Copy the traces you submit to `evidence/`. Check them first for keys,
  personal data, and absolute file paths.

Use the assignments published on the course website as the source of truth.
