# Детальний план реалізації (Roadmap): LilStudio

Цей документ описує поетапний план розробки, інтеграції, ліцензійного оформлення та тестування лінійки додатків **LilStudio**. План базується на **форку [promin-tts](https://github.com/Karnemorkon/promin-tts) з поетапним видаленням** невідповідних підсистем, перенесенні текстового фронтенду з [holos-tts-core](https://github.com/Karnemorkon/holos-tts-core) та акустичній моделі [Morkon/liltts-19-voices-emotional-tts](https://huggingface.co/Morkon/liltts-19-voices-emotional-tts) (база: [skypro1111/liltts](https://huggingface.co/skypro1111/liltts)).

> **Поточний стан репозиторію:** у каталозі наразі є лише план/ТЗ (без коду форку). Першим кроком є bootstrap форку `promin-tts` у цей репозиторій/робочу гілку та подальше поетапне видалення зайвого.

## 0. Зафіксовані архітектурні рішення

- **База:** fork `promin-tts` + поетапне видалення (не перепис з нуля).
- **Веб-студія:** цільовий перепис на `Axum + Askama + htmx` (вбудовані ассети, без Node.js/React SPA у цільовому продукті).
- **Десктоп:** нативний тонкий клієнт на `egui/Slint` з **вбудованим локальним сервером** за замовчуванням; опційно — підключення до віддаленого `lilstudio-server-web`.
- **Android:** офлайн-режим через **ONNX Runtime Mobile**; MVP — системний `TextToSpeechService` (мережевий проксі на `/v1/audio/speech`).
- **Back-ASR:** цільовий PoC — `sherpa-onnx` (українська модель). `TinyASR` розглядати лише після невдалого/недостатнього PoC `sherpa-onnx`.
- **Юридичний блок до коду:** перед реалізацією функціоналу додати `THIRD_PARTY_LICENSES.md` та дисклеймер неафілійованості з `skypro1111/liltts`.
- **Контракт моделі `liltts` (нормативний):** `model.onnx` + `model.json`; `sample_rate=24000`, `hop=256`, `max_tokens=512`, `max_frames=3000`, `speed_per_symbol=true`; inputs: `tokens, stress, voice, speed, pitch_shift, pitch_range, style, style_strength, style_weights`; outputs: `audio, durations`; 19 voices / 12 styles у порядку з `model.json`.

## 1. Огляд етапів та послідовність робіт

Послідовність мінімізує ризик: спочатку bootstrap/ліцензії/контракт inference, потім текстовий паритет, потім headless MVP, і лише після цього студійні інтерфейси.

| Етап | Назва та основний фокус | Ключові результати (Deliverables) | Орієнтовний термін |
| :--- | :--- | :--- | :--- |
| **Етап 0** | Bootstrap форку, очищення, ліцензії, бренд | Fork `promin-tts` імпортовано; `THIRD_PARTY_LICENSES.md` + дисклеймер додані до коду; прибрано clone/Gemma/M2M100/Holos-специфічний шлях для liltts; базовий `lilstudio-*` workspace | 1–2 тижні |
| **Етап 1** | Інференс `liltts` (ONNX контракт) + golden/smoke | `lilstudio-infer` з `model.onnx`+`model.json`, `speed_per_symbol`, `style_weights` у правильному порядку; golden/smoke-тести; виміри RTF/RAM | 1–2 тижні |
| **Етап 2** | Текстовий фронтенд + аудіо-склейка + headless MVP | `lilstudio-text` (наголоси/нормалізація/словник), `lilstudio-audio` (кросфейд/паузи/gain), `lilstudio-server-headless` (OpenAI API, далі Wyoming/WS/MCP) | 1–2 тижні |
| **Етап 3** | Проєкт `.speechproj`, експорт, Back-ASR PoC | `lilstudio-core` + `lilstudio-export`; `lilstudio-asr` PoC на `sherpa-onnx` (WER/CER/RAM/RTF/ліцензія); `TinyASR` лише якщо PoC не пройшов | 1–2 тижні |
| **Етап 4** | Веб-студія `Axum + Askama + htmx` | 3-панельний редактор, Selection Toolbar, Smart Snap, міксер стилів, A/B тейки, `stress_user.txt`, атрибуція CC BY 4.0 | 2–3 тижні |
| **Етап 5** | Нативний десктоп `egui/Slint` + Android | Desktop з вбудованим локальним сервером (Linux/Windows); Android `TextToSpeechService` proxy MVP + offline PoC на ONNX Runtime Mobile | 2–4 тижні |

## 2. Детальний план робіт за етапами

### Етап 0. Bootstrap форку, ліцензії та очищення (1–2 тижні)

Мета — отримати чисту, юридично оформлену базу LilStudio без клонування голосу та зайвих важких компонентів.

1. **Fork/bootstrap репозиторію**: імпортувати код `promin-tts` у репозиторій LilStudio (збереження історії комітів — бажано), створити структуру `crates/` (`lilstudio-*`) та `apps/`; забезпечити збірку мінімального каркаса.
2. **Ліцензії та бренд (до коду функціоналу)**: додати `THIRD_PARTY_LICENSES.md` та дисклеймер у `README.md` / «Про програму»: LilStudio — незалежний проєкт, не афілійований з `skypro1111/liltts`. У `THIRD_PARTY_LICENSES.md` розділити: код/ваги/датасети/референси, ліцензії та вимоги атрибуції (зокрема CC BY 4.0 для `ukrainian_emotional_dataset` та атрибуція для похідної моделі).
3. **Поетапне видалення**: прибрати клонування голосу (`voice_encoder.onnx`, `speakers/*.npy`, clone API/UI), `Gemma-3-270M`/`M2M100` verbalizer, HolosTTS bundle-специфічний шлях для liltts (bundle loader, 1000-frame Holos guard як глобальне правило), зайві пресети/рольові залежності на Holos voices.
4. **CI/якість**: налаштувати `fmt`, `clippy`, тести, базову Linux-збірку; зафіксувати цільові платформи (`linux/amd64`, `linux/arm64`, Windows для desktop).

*Критерій приймання*: репозиторій збирається; у дереві немає цільових шляхів клонування/важких verbalizer; `THIRD_PARTY_LICENSES.md` і дисклеймер присутні до початку функціональних змін.

### Етап 1. Інференс `liltts` та перевірка контракту моделі (1–2 тижні)

Мета — підтвердити реальний ONNX-контракт `liltts` до побудови UI/аудіо-пайплайна.

1. **`lilstudio-infer` (ONNX Runtime/`ort`)**: завантажити `model.onnx` і `model.json`, валідувати `frontend_fingerprint`, `symbols`, `voices`, `styles`, `inputs/outputs`.
2. **Контракт входів/виходів**: формувати `tokens/stress/voice/speed/pitch_shift/pitch_range/style/style_strength/style_weights` згідно з `model.json`; `style_weights` — `[1, 13]` (індекс 0 = нейтральна, далі `styles` у порядку з `model.json`, значення `[-1, +1]`); `speed` — скаляр `[1]` або вектор `[T]` (`speed_per_symbol=true`). Фактичні форми перевірено smoke-тестом на реальному `model.onnx`.
3. **Обмеження графа (врахувати в API/UI)**: немає входу логічного фокусу (`*word*` focus) в ONNX; шум/результат детермінований при однакових параметрах (фіксований seed у графі). Для альтернативного тейка змінювати `style_strength/style_weights/pitch_shift/speed`.
4. **Golden/smoke + бенчмарки**: 10–20 фраз з фіксованими параметрами (голос/стиль/мікс/швидкість/пітч), перевірка тривалості/RMS/peak/hash (де доречно), smoke на 19 голосів і 12 стилів. Заміряти cold start, RTF, peak RAM.

*Критерій приймання*: синтез стабільний для всіх 19 голосів і 12 стилів; контракт `model.json` підтверджено кодом; є задокументовані RTF/RAM (не припущення).

### Етап 2. Текстовий фронтенд, аудіо-конвеєр і headless MVP (1–2 тижні)

Мета — отримати перший робочий продукт для API/HA/ботів.

1. **`lilstudio-text`**: парсинг інлайн-розмітки (`[speed]`, `[vol]`/gain, `[pause]`, `[style=...;str=...]`), `pronunciation` rules, `stress_user.txt` (пріоритет), ручні наголоси `+`, `U+0301` (`´`), `U+02C8` (`ˈ`) з нормалізацією до формату `symbols/frontend_fingerprint`.
2. **Нормалізація/наголоси**: `lilnormalizer-uk` v11 INT8 (3 графи) -> `lilstressor-uk` v17 INT8 -> `stress.trie` fallback; англійська транслітерація; токенізація з урахуванням `max_tokens/max_frames` (розбиття довгих фраз).
3. **`lilstudio-audio`**: поділ репліки на підсегменти при зміні стилю; trim тиші (до 10 мс), fade 5 мс, crossfade 15–30 мс на пунктуаційних межах, опційна мікропаузa 60–120 мс для різких стиків; `gain_db`; конвертація float32->PCM16/WAV.
4. **`lilstudio-server-headless`**: MVP `POST /v1/audio/speech` (OpenAI-сумісний) + базовий HTTP synth; далі Wyoming TCP, WebSocket PCM16, MCP. Multi-arch Docker (`amd64`, `arm64`) після локальних замірів.

*Критерій приймання*: текст з наголосами/міксами/швидкістю/гучністю озвучується end-to-end; `stress_user.txt` перекриває автонаголос; є фактичні виміри RAM/RTF.

### Етап 3. `.speechproj`, експорт і Back-ASR PoC (1–2 тижні)

Мета — підготувати студійну модель даних і легкий QC без важкого ASR за замовчуванням.

1. **`lilstudio-core`**: `.speechproj`, каскад персонаж -> глава -> репліка -> фрагмент; `style_weights/style_strength/speed/gain_db/pitch_shift/pitch_range`; тейки; інвалідація кешу по fingerprint моделі/налаштувань/тексту.
2. **`lilstudio-export`**: M4B/MP3/OGG/Opus/FLAC + SRT/VTT/ASS; метадані/обкладинка; атрибуція.
3. **`lilstudio-asr` (PoC, feature flag)**: інтегрувати **`sherpa-onnx`** як цільовий бекенд для українського Back-ASR (streaming/offline модель обрати за PoC). Оцінити WER/CER, latency, RAM, розмір моделі, ліцензію ваг/коду, простоту інтеграції. **`TinyASR` розглядати лише після PoC `sherpa-onnx`**, якщо він не проходить критерії.

*Критерій приймання*: проєкт рендериться в аудіо+субтитри; по ASR є звіт PoC і прийняте рішення (або обґрунтований fallback).

### Етап 4. Веб-студія `Axum + Askama + htmx` (2–3 тижні)

Мета — зробити цільовий легкий веб-інтерфейс без Node.js/SPA.

1. **Каркас UI**: `Axum + Askama + htmx` + SSE для прогресу; вбудовані статичні ассети в бінарник. Три панелі: глави/ролі, стрічка реплік, інспектор параметрів.
2. **Редактор без ручних тегів**: Selection Toolbar (наголос, «У словник», емоція/мікс, швидкість, гучність, пауза, сміх), Smart Snap меж до слів/пунктуації, попередження на різкому стику.
3. **Прев’ю/A-B**: програвання тейків, перегенерація тейка зі зміною параметрів (для обходу детермінізму), «Прослухати зв’язку» сусідніх реплік.
4. **Словники та QC**: редагування `stress_user.txt` і `pronunciation` rules, панель QC/ASR, кнопка копіювання атрибуції (CC BY 4.0) для описів.

*Критерій приймання*: користувач проходить сценарій імпорт -> ролі -> розмітка -> прев’ю -> експорт без ручного введення службових тегів.

### Етап 5. Нативний десктоп і Android (2–4 тижні)

Мета — поставити клієнти поверх стабільного ядра/API.

1. **Desktop `egui/Slint`**: обрати фреймворк коротким прототипом (складність кастомного текстового редактора, CPU idle, пакування). За замовчуванням для MVP — `egui` (швидший цикл), `Slint` — якщо потрібен нижчий idle/render overhead.
2. **Вбудований локальний сервер**: десктоп запускає локальний `lilstudio-server` як дочірній/вбудований процес і працює як тонкий клієнт через локальний HTTP/WS/SSE; опційно підтримати підключення до віддаленого сервера.
3. **Android MVP (proxy)**: системний `TextToSpeechService`, що пересилає запити на `/v1/audio/speech` домашнього сервера (LAN/VPN), мінімальний буфер і кеш.
4. **Android offline (PoC/реалізація)**: ONNX Runtime Mobile (XNNPACK) для `model.onnx`; інтегрувати мінімальний `lilstudio-text` (словник/наголоси) і оцінити розмір/RTF/RAM/батарею. Нормалізатор/стресор підключати за результатами замірів.

*Критерій приймання*: desktop працює на Linux/Windows без WebKit і з вбудованим локальним сервером; Android proxy працює як системний TTS; offline-режим має виміряні RTF/RAM/енергоспоживання.

## 3. Критерії вимірювань і ризики (обов’язково)

- **Продуктивність:** фіксувати cold start, warm latency, RTF, peak RAM для headless/desktop/android окремо; не публікувати SLO без вимірів.
- **Якість тексту:** golden-тести на наголоси (`+`, `U+0301`, `U+02C8`), `stress_user.txt`, числа/дати/абревіатури, EN-транслітерацію.
- **Якість аудіо:** перевірка стиків стилів (клік/стрибок гучності), рівень гучності, відсутність артефактів обрізання.
- **ASR PoC критерії:** українська якість (WER/CER на тестовому наборі), розмір моделі, RAM/CPU, ліцензія, стабільність інтеграції.
- **Ліцензії:** жодного релізу без `THIRD_PARTY_LICENSES.md`, дисклеймера неафілійованості та атрибуції CC BY 4.0.

## 4. Рекомендований порядок MVP (мінімальний шлях до цінності)

1. Етап 0 (fork + ліцензії + очистка).
2. Етап 1 (infer контракт liltts).
3. Етап 2 (text+audio+headless OpenAI API).
4. Етап 4 мінімальний (web редактор без повного ASR/desktop/android).
5. Етап 3 (експорт + ASR PoC).
6. Етап 5 (desktop з вбудованим локальним сервером, Android proxy, потім offline).
