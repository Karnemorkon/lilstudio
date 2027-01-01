# Технічне завдання: LilStudio — модульна екосистема українського емоційного синтезу мовлення

Цей документ визначає архітектурні, функціональні, ліцензійні та технічні вимоги до створення **LilStudio** — модульної лінійки додатків для синтезу українського мовлення без Python у рантаймі та без функції клонування голосу. Базою є **fork [promin-tts](https://github.com/Karnemorkon/promin-tts) з поетапним видаленням** невідповідних компонентів, текстовий фронтенд переноситься з [holos-tts-core](https://github.com/Karnemorkon/holos-tts-core), а акустичним синтезатором є 19-голосна емоційна модель [Morkon/liltts-19-voices-emotional-tts](https://huggingface.co/Morkon/liltts-19-voices-emotional-tts) (база: [skypro1111/liltts](https://huggingface.co/skypro1111/liltts)).

> **Важливо (поточний стан):** у поточному каталозі є лише документи. Реалізація починається з bootstrap форку `promin-tts` у репозиторій LilStudio.

---

## 1. Мета, зафіксовані рішення та стратегія полегшення

### 1.1. Мета
Перетворити `promin-tts` на легке спільне ядро, з якого збираються серверні, десктопні та мобільні продукти LilStudio (Linux, Windows, Docker, Android) без Python у рантаймі та без клонування голосу.

### 1.2. Зафіксовані рішення (обов’язкові)
- **Fork + поетапне видалення** коду/залежностей, які не належать цільовій архітектурі liltts.
- **Веб-студія:** перепис на `Axum + Askama + htmx` (вбудовані ассети, без Node.js/React SPA у цільовому продукті).
- **Desktop:** нативний `egui/Slint` з **вбудованим локальним сервером** за замовчуванням; опційно підключення до віддаленого сервера.
- **Android:** `ONNX Runtime Mobile` для офлайн-режиму; MVP — системний `TextToSpeechService` (проксі на `/v1/audio/speech`).
- **Back-ASR:** PoC `sherpa-onnx` (українська модель) як цільовий напрям; `TinyASR` — лише після PoC, якщо `sherpa-onnx` не проходить критерії.
- **До коду:** додати `THIRD_PARTY_LICENSES.md` і дисклеймер неафілійованості з `skypro1111/liltts`.

### 1.3. Що вилучається з цільового продукту
- Клонування голосу: `voice_encoder.onnx`, `speakers/*.npy`, clone API/UI/DTO.
- Важкі/зайві verbalizer-шляхи: `Gemma-3-270M`, `M2M100`.
- HolosTTS-специфічні припущення у новому inference-шляху liltts: bundle encoder/prosody/decoder як обов’язковий формат, глобальне правило `1000 frames` Holos, voice preset NPZ-потік для клонування.
- Python runtime-залежності.

### 1.4. Порівняння вихідних і цільових компонентів

| Підсистема | Вихідний компонент у `promin-tts` | Цільовий компонент у LilStudio | Ефект / примітка |
| :--- | :--- | :--- | :--- |
| **TTS-синтезатор** | HolosTTS bundle + `voice_encoder.onnx` (клонування) | `model.onnx` (~74 МБ, opset 17) + `model.json` (`Morkon/liltts-19-voices-emotional-tts`) | Менше моделей, 19 голосів, 12 емоцій, без клонування |
| **Вербалізація** | Gemma-3-270M INT8 (227 МБ) або M2M100 | `lilnormalizer-uk` v11 INT8 (14,13 МБ, 3 графи) + rule fallback | Значно менший розмір, детермінованіший пайплайн |
| **Наголоси** | `stress.trie` + accentor-lite | `stress_user.txt` (пріоритет) + ручні маркери + `lilstressor-uk` v17 INT8 (22,4 МБ) + `stress.trie` fallback | Краща точність + контроль користувача |
| **Back-ASR** | `speech-uk/w2v-bert-v3-onnx` (~2,3 ГБ) | PoC `sherpa-onnx` (українська модель); `TinyASR` лише після PoC | Рішення приймається за вимірами WER/CER/RAM/RTF/ліцензії |
| **Web UI** | React + TypeScript + Vite (вбудований SPA) | `Axum + Askama + htmx` (server-rendered, вбудовані ассети) | Менше фронтенд-інфраструктури, інший цикл розробки |
| **Desktop** | Tauri 2 (WebKit/GTK залежність) | Нативний `egui/Slint` + вбудований локальний сервер | Без WebKit runtime, простіший offline desktop UX |

---

## 2. Модульна структура Cargo Workspace

Репозиторій організовується як Cargo Workspace (на основі fork `promin-tts`) з розділенням `crates/` і `apps/`.

### 2.1. Спільне ядро (`crates/`)
- `lilstudio-core` — доменні моделі `.speechproj`, каскад налаштувань (персонаж/глава/репліка/фрагмент), 19 голосів, 12 стилів, пресети міксів, тейки, задачі.
- `lilstudio-text` — парсинг розмітки, `pronunciation.json`, `stress_user.txt`, нормалізація (`lilnormalizer-uk`), наголоси (`lilstressor-uk` + trie fallback), транслітерація EN, токенізація за `model.json`.
- `lilstudio-infer` — бекенд ONNX Runtime (`ort`) для `model.onnx` + `model.json`; валідація контракту; формування вхідних тензорів.
- `lilstudio-audio` — PCM16/float32 24 kHz mono, сегментація по стилях, trim/fade/crossfade, `gain_db`, паузи, поліфонічне зміщення (`start_offset_ms`), нормалізація/діагностика.
- `lilstudio-asr` — опційний Back-ASR (feature flag), PoC бекенд `sherpa-onnx`, звіт WER/CER + вирівнювання.
- `lilstudio-export` — експорт M4B/MP3/OGG/Opus/FLAC + SRT/VTT/ASS.
- `lilstudio-proto` — HTTP/WS DTO та клієнт для desktop/android/web-клієнтських сценаріїв.

### 2.2. Застосунки (`apps/`)
- `lilstudio-server-headless` — API/Wyoming/WS/MCP сервер для HA/ботів/асистентів.
- `lilstudio-server-web` — серверна студія (`Axum + Askama + htmx`) + API.
- `lilstudio-desktop` — нативний `egui/Slint` клієнт із вбудованим локальним сервером (default) або віддаленим підключенням.
- `lilstudio-android` — Android `TextToSpeechService` (proxy MVP) + offline режим на ONNX Runtime Mobile.

---

## 3. Нормативний контракт моделі `liltts` (MVP/сумісність)

Джерело істини: `model.json` з `Morkon/liltts-19-voices-emotional-tts`.

### 3.1. Артефакти
- `model.onnx` (~74 МБ, opset 17)
- `model.json` (обов’язковий, поруч із `model.onnx`)

### 3.2. Параметри (підтверджено)
- `sample_rate = 24000`, `hop = 256`
- `max_tokens = 512`, `max_frames = 3000`
- `speed_per_symbol = true`
- `frontend = liltts.ukrainian`, `frontend_fingerprint` — використовується для валідації сумісності токенізації

### 3.3. Входи / виходи
- **Inputs:** `tokens`, `stress`, `voice`, `speed`, `pitch_shift`, `pitch_range`, `style`, `style_strength`, `style_weights`
- **Outputs:** `audio`, `durations`
- **Фактичні форми тензорів (перевірено на `model.onnx` через ORT):**
  `tokens [1, T] int64`, `stress [1, T] int64`, `voice [1] int64`, `speed [1]` **або** `[T] float32` (`one_or_tokens`), `pitch_shift [1] float32`, `pitch_range [1] float32`, `style [1] int64`, `style_strength [1] float32`, `style_weights [1, 13] float32`.
  **Важливо:** `style_weights` має **13** каналів: індекс `0` — нейтральна, індекси `1..=12` відповідають `model.json::styles` у фіксованому порядку.

### 3.4. Голоси (19, фіксований порядок)
`Siren, Boyd, alt, mezzo_warm, mezzo_sharp, soprano_bright, bass_deep, tenor_drama, tenor_bright, girl, boy, child_young, child_older, female_young, female_mature, female_old, male_young, male_mature, male_old`

### 3.5. Стилі (12, фіксований порядок `style_weights`)
`excited, angry, happy, annoyed, sad, surprised, thoughtful, curious, whispers, shouting, sarcastic, laughing`

### 3.6. Обмеження графа (обов’язково врахувати)
- Немає ONNX-входу логічного фокусу (`*слово*` / focus) — не обіцяти як модельну функцію в ONNX.
- Результат детермінований при однакових параметрах (фіксований seed у графі). Для альтернативного тейка змінювати `style_strength/style_weights/pitch_shift/speed`.
- Локальна швидкість має застосовуватися через **покадровий/посимвольний вектор `speed`** (а не постфактум зміною темпу WAV).

---

## 4. Функціональні вимоги до спільного ядра

### 4.1. Текстовий конвеєр, наголоси та словники (`lilstudio-text`)

Порядок обробки фіксований:

1. **Парсинг розмітки і нормалізація керуючих конструкцій**
   - Теги: `[speed=...]...[/speed]`, `[vol=+NdB]...[/vol]` (або еквівалентний синтаксис gain), `[pause 500ms]`, `[style=...;str=...]...[/style]`.
   - Розпізнавання сміху/паралінгвістики (`ха-ха-ха`, `хе-хе`, `х-х`) як текстових токенів фронтенду.

2. **Правила вимови (`pronunciation`)**
   - Глобальні + проєктні правила (проєктні мають пріоритет).

3. **Користувацький словник наголосів `stress_user.txt` (найвищий пріоритет)**
   - Формат записів сумісний з `holos-tts-core` (наприклад `ка+ва`).
   - Застосовується до нейромережевого наголошення.
   - Редагування через API/UI з миттєвим застосуванням (без перезапуску сервера).

4. **Ручні наголоси у тексті (підтримати всі)**
   - `+` після голосної (сумісність з holos-core стилем; якщо `+` стоїть не після голосної — переносити на наступну голосну).
   - `U+0301` (комбінований акут) / `´` після наголошеної голосної.
   - `U+02C8` (`ˈ`) до/після наголошеної голосної (сумісність з liltts фронтендом).
   - Усі ручні маркери нормалізуються у внутрішній формат, сумісний із `symbols`/`frontend_fingerprint` моделі.

5. **Нейронна вербалізація чисел/дат/абревіатур**
   - `lilnormalizer-uk` v11 INT8 (3 графи: encoder/spans/decoder_step), детерміновані guardrails.
   - Rule-based fallback при відсутності моделі/помилці завантаження.

6. **Контекстний наголос**
   - `lilstressor-uk` v17 INT8 для омонімів/OOV.
   - Fallback: `stress.trie` (словниковий).

7. **Англійська транслітерація / mixed-language**
   - Транслітерація англ. слів/абревіатур за правилами (словник + rule fallback), збереження токенів з цифрами (`4G`, `COVID-19`) згідно з політикою фронтенду.

8. **Токенізація та ліміти**
   - Мапінг у `symbols` з `model.json`.
   - Розбиття довгих фраз з урахуванням `max_tokens`/`max_frames`.

### 4.2. Інференс (`lilstudio-infer`)

1. Завантаження й валідація `model.onnx` + `model.json` (включно з fingerprint/symbols/voices/styles).
2. Формування тензорів входу у точній відповідності до контракту.
3. Підтримка 19 фіксованих голосів і 13-елементного `style_weights` (`[нейтральна, 12 стилів]`, значення `[-1.0, +1.0]`) + `style_strength`.
4. Підтримка `pitch_shift`, `pitch_range`, `speed` (посимвольний вектор при розмітці швидкості).
5. Без voice cloning, без `voice_encoder`, без `audio_base64` reference cloning.
6. Логи/метрики: час inference, RTF, тривалість аудіо, помилки валідації контракту.

### 4.3. Аудіо-обробка (`lilstudio-audio`)

Оскільки стиль/ваги застосовуються на весь виклик inference, емоційні зміни в межах репліки реалізуються через сегментацію:

1. **Сегментація**: розбивати репліку на підсегменти при зміні `[style]`.
2. **Синтез сегментів**: окремий inference на сегмент із власним `style/style_strength/style_weights/speed`.
3. **Постобробка сегмента**: trim стартової тиші (до 10 мс), fade-in/out 5 мс.
4. **Склейка**:
   - на пунктуаційній межі — crossfade 15–30 мс;
   - на різкому стику без паузи — crossfade + опційна мікропаузa 60–120 мс (налаштовувано/з підказкою UI).
5. **Гучність**: локальний `gain_db` (тег/інспектор) + вирівнювання рівня.
6. **Пауза**: `[pause Nms]` як генерація тиші в таймлайні.
7. **Поліфонія**: зміщення `start_offset_ms` для реплік/ефектів (діалоги/перекриття).
8. **Фінальний рендер**: нормалізація (EBU R128 / ACX-орієнтир), діагностика clipping/DC offset/аномальних пауз.

---

## 5. Формат проєкту `.speechproj` та інлайн-розмітка

### 5.1. Каскад налаштувань
Нижчий рівень перевизначає лише явно задані поля:
1. **Персонаж (роль)**
2. **Глава**
3. **Репліка**
4. **Фрагмент тексту (інлайн-теги)**

Параметри: `voice`, `style_weights`, `style_strength`, `speed`, `gain_db`, `pitch_shift`, `pitch_range`, `start_offset_ms` (де застосовно), метадані тейків.

### 5.2. Інлайн-розмітка (внутрішній формат)

| Тип | Синтаксис (орієнтир) | Виконання | Примітка |
| :--- | :--- | :--- | :--- |
| Швидкість | `[speed=0.85]...[/speed]` | `lilstudio-text` -> `lilstudio-infer` | перетворюється на посимвольний вектор `speed` |
| Гучність | `[vol=+3dB]...[/vol]` | `lilstudio-audio` | локальний gain після синтезу |
| Емоція/мікс | `[style=whispers:0.8,sad:0.4;str=1.2]...[/style]` | `lilstudio-infer` + `lilstudio-audio` | сегментація + склейка |
| Пауза | `[pause 500ms]` | `lilstudio-audio` | вставка тиші |
| Сміх | `ха-ха-ха`, `хе-хе`, `х-х` | `lilstudio-text`/tokenizer | текстова паралінгвістика |
| Ручний наголос | `+`, `´` (U+0301), `ˈ` (U+02C8) | `lilstudio-text` | пріоритет над автонаголосом |

> Примітка: фінальний синтаксис тегів має бути сумісним з парсером і серіалізуватись у `.speechproj` стабільно (з версією схеми).

---

## 6. Вимоги до UI (Web Studio, Axum + Askama + htmx)

### 6.1. Архітектура UI
- `Axum + Askama + htmx` (server-rendered).
- SSE/WS для прогресу задач, статусів генерації, прев’ю.
- Вбудовані статичні ассети в бінарник (без Node.js runtime у продукті).

### 6.2. Основний макет (3 панелі)
1. **Ліва панель**: глави, статуси (`empty/queued/running/completed/stale`), ролі (19 голосів), прев’ю голосу.
2. **Центр**: стрічка реплік (роль/бейджі voice/style/speed/gain), редактор тексту з візуальними маркерами тегів (без обов’язкового ручного вводу тегів).
3. **Права панель (інспектор)**: контекст «Глава / Репліка», пресети міксів, 12 слайдерів `style_weights`, `style_strength`, `speed`, `gain_db`, `pitch_shift`, `pitch_range`, reset-to-inherited.

### 6.3. Обов’язкові UX-функції редактора
- **Selection Toolbar**: «Наголос», «У словник», «Емоція/Мікс», «Швидкість», «Гучність (дБ)», «Пауза», «Сміх».
- **Smart Snap**: межі виділення для style-тегів притягуються до слів/пунктуації; при різкому стику показувати підказку (додати мікропаузу/пересунути межу).
- **A/B тейки**: перегенерація з варіацією параметрів (для обходу детермінізму графа), вибір активного тейка.
- **Прослухати зв’язку**: зведення сусідніх реплік/сегментів для перевірки стиків.
- **Словники**: редактор `stress_user.txt` та `pronunciation` (глобальні/проєктні).
- **QC/Атрибуція**: панель WER/CER (якщо ASR увімкнено), кнопка копіювання атрибуції CC BY 4.0.

---

## 7. Десктоп і Android вимоги

### 7.1. Desktop (`lilstudio-desktop`, `egui/Slint`)
- Нативний клієнт без WebKit/GTK webview runtime.
- **За замовчуванням запускає вбудований локальний сервер** (локальний API/WS/SSE) і підключається до нього.
- Опційний режим: підключення до віддаленого `lilstudio-server-web/headless`.
- UI-паритет з ключовими функціями студії (редактор, інспектор, тейки, експорт, словники).
- Пакування: Linux (AppImage/tar.gz), Windows (portable/installer).

### 7.2. Android (`lilstudio-android`)

#### Режим А (MVP, мережевий proxy)
- Реалізація системного `TextToSpeechService`.
- Пересилання запитів на `POST /v1/audio/speech` домашнього/віддаленого сервера (LAN/VPN).
- Мінімальний локальний footprint (буферизація аудіо, налаштування endpoint/voice/style).

#### Режим Б (offline, ONNX Runtime Mobile)
- Інференс `model.onnx` локально через ONNX Runtime Mobile (XNNPACK).
- Інтеграція мінімального текстового фронтенду (наголоси/словник обов’язково; нормалізатор/стресор — за результатами продуктивності).
- Обов’язкові заміри: RTF, peak RAM, battery/thermal, розмір APK/моделей.

---

## 8. Back-ASR (PoC-політика)

### 8.1. Цільовий PoC
- Бекенд: **`sherpa-onnx`** (українська модель, streaming або offline залежно від результатів PoC).
- Інтеграція через `lilstudio-asr` з feature flag.

### 8.2. Критерії прийняття PoC
- Якість: WER/CER на узгодженому українському тест-наборі (та порівняння з поточним heavy baseline, якщо доступний).
- Продуктивність: latency, RTF, peak RAM на CPU (desktop/server) і оцінка для Android.
- Практичність: розмір моделі(ей), складність інтеграції, offline-робота.
- Ліцензії: сумісність коду і ваг моделі.

### 8.3. Fallback
- `TinyASR` розглядати **лише після PoC `sherpa-onnx`** і лише за умови, що `sherpa-onnx` не проходить критерії.
- До завершення PoC ASR лишається опційним модулем (не блокером MVP headless/web).

---

## 9. Протоколи/API (MVP -> розширення)

### 9.1. MVP (обов’язково)
- `POST /v1/audio/speech` (OpenAI-сумісний синтез)
- Базовий HTTP endpoint для внутрішніх клієнтів (`/api/tts` або еквівалент)

### 9.2. Розширення (після MVP)
- Wyoming TCP (Home Assistant)
- WebSocket PCM16 streaming
- MCP (HTTP + stdio proxy, якщо потрібно сумісність з MCP-клієнтами)
- SSE для прогресу довгих задач (web/desktop)

### 9.3. Вимоги до формату аудіо
- Внутрішній канон: float32 mono 24 kHz.
- Зовнішні формати: WAV/PCM16 (за endpoint), далі експорт у MP3/OGG/FLAC/M4B через `lilstudio-export`.

---

## 10. Нефункціональні вимоги

- **Без Python runtime** у продакшн-компонентах.
- **Відтворюваність**: golden-тести текстового фронтенду і smoke/golden inference.
- **Продуктивність**: обов’язкові виміри cold start / warm latency / RTF / peak RAM на кожному цільовому класі пристроїв (не публікувати SLO без вимірів).
- **Стабільність**: атомарні записи проєктів/словників, відновлення після збоїв, версіонування схеми `.speechproj`.
- **Спостережуваність**: структуровані логи, метрики тривалості, помилки контракту моделі.
- **Портативність**: Linux/Windows/Docker (headless/web), desktop Linux/Windows, Android.

---

## 11. Юридична чистота, ліцензування та атрибуція

### 11.1. Обов’язкові файли/тексти (до функціонального коду)
- `THIRD_PARTY_LICENSES.md`
- Дисклеймер неафілійованості з `skypro1111/liltts` у `README.md` та в UI («Про програму»)

### 11.2. Що обов’язково зафіксувати в `THIRD_PARTY_LICENSES.md`
Розділити по категоріях:
- **Код** (ліцензія + посилання + copyright/notice)
- **Ваги моделей** (ліцензія + джерело)
- **Датасети/референси** (ліцензія + спосіб використання)
- **Похідні зміни** (що саме змінено)

Мінімальний перелік для цього проєкту:
- `skypro1111/liltts` — код Apache-2.0, ваги MIT
- `skypro1111/ukrainian_emotional_dataset` — CC BY 4.0 (включно з атрибуцією для Siren/Boyd)
- `Morkon/liltts-19-voices-emotional-tts` — MIT (ваги), з описом походження 17 тембрів (OpenVoice V2 MIT, референси Common Voice 27.0 Ukrainian CC0, HolosTTS audio як темброві референси)
- `lilnormalizer-uk` / `lilstressor-uk` — ваги Apache-2.0, код MIT (з урахуванням NOTICE/INT8 похідних у дзеркалах)
- `promin-tts`, `holos-tts-core` — MIT (кодова база/ідеї/порти)

### 11.3. Політика атрибуції та етики
- Додати кнопку/шаблон атрибуції (для YouTube/подкастів) з посиланням на модель та ліцензію CC BY 4.0 там, де це потрібно.
- Явно заборонити використання для імітації реальних осіб без згоди та для дезінформації (в документації та UI-політиці).

---

## 12. Критерії приймання (DoD) по MVP

MVP вважається завершеним, коли:
- Є fork/bootstrap репозиторію з `THIRD_PARTY_LICENSES.md` і дисклеймером.
- `lilstudio-infer` синтезує `model.onnx` за контрактом `model.json` (19 voices / 12 styles / speed_per_symbol / style_weights).
- `lilstudio-text` проходить golden-тести (наголоси `+`, `U+0301`, `U+02C8`, `stress_user.txt`, нормалізація).
- `lilstudio-server-headless` надає робочий `POST /v1/audio/speech`.
- Є виміряні RTF/RAM (не лише оцінки).
- Веб-студія (Axum+Askama+htmx) підтримує базовий сценарій редагування + прев’ю + експорт (або MVP-сценарій, визначений у плані релізу).
- Desktop запускає вбудований локальний сервер і працює як нативний клієнт.

---

## 13. Відкриті питання (потрібно закрити до релізу відповідних етапів)

- Яка саме українська модель `sherpa-onnx` обирається для PoC (streaming/offline, розмір, ліцензія).
- Чи потрібен у MVP WebSocket PCM16 і MCP, чи достатньо OpenAI API + SSE.
- Який GUI-фреймворк затверджується після прототипу: `egui` чи `Slint`.
- Який мінімальний склад offline Android (з/без `lilnormalizer-uk`, з/без `lilstressor-uk`) проходить цільові RTF/RAM.
- Чи переносити повний функціонал promin-tts редактора в першу версію веб-UI, чи робити staged parity.
