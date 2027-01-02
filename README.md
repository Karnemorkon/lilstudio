# LilStudio

Модульна екосистема українського емоційного синтезу мовлення на базі fork [promin-tts](https://github.com/Karnemorkon/promin-tts) з поетапним видаленням клонування голосу та важких зайвих підсистем.

> **Дисклеймер / Disclaimer:** **LilStudio є незалежним програмним продуктом і не афілійований, не спонсорується та не підтримується автором базових моделей `skypro1111/liltts`, `skypro1111/lilnormalizer-uk` чи `skypro1111/lilstressor-uk`.** Усі права на оригінальні моделі, ваги та датасети належать їхнім законним авторам. Див. [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

## Поточний стан

**Етап 0 (fork + поетапне видалення) — виконано:**
- fork `promin-tts` імпортовано з повною git-історією (`upstream/main` є предком поточної гілки); додано юридичні артефакти (`THIRD_PARTY_LICENSES.md`, дисклеймер); вихідний README збережено в [docs/PROMIN_UPSTREAM_README.md](docs/PROMIN_UPSTREAM_README.md).
- видалено заборонені/зайві шляхи форку: `speech-server` (clone API/UI, React/Vite, старий ASR), `speech-inference` (Gemma-3-270M, `voice_encoder.onnx`, Holos bundle), `speech-asr` (W2V-BERT), `speech-core::custom_voices`, `speech-text::gemma_prep`, Tauri/Node desktop, Python-скрипти та застарілі Dockerfile/compose. Залишено Rust-only ядро проєктів/тексту/аудіо (`speech-core`, `speech-text`, `speech-audio`).
- реалізовано Rust-only пайплайн і headless сервер: `lilstudio-text`, `lilstudio-stress`, `lilstudio-normalizer`, `lilstudio-infer`, `lilstudio-audio`, `lilstudio-pipeline`, `lilstudio-server`.
- реалізовано веб-студію `Axum + Askama + htmx` з вбудованими ассетами (без Node/CDN): форма синтезу з вибором голосу/емоції/швидкості/тону, відтворення WAV та редактор `stress_user.txt`.
- реалізовано ядро `.speechproj` і рендер глав (`lilstudio-core`) та експорт (`lilstudio-export`: M4B/MP3/OGG/FLAC + SRT/VTT/ASS), перевірені живим smoke з реальними ONNX-моделями.
- розширено веб-студію до трипанельного редактора проєкту (`/ui/studio`): імпорт тексту й `.speechproj`, глави, ролі → голоси, репліки з A/B тейками та міксом емоцій, словник наголосів («у словник»), SSE-прогрес рендеру (`/ui/studio/events`), збірка глави (пауза 80 мс, пік 0.99), експорт WAV/MP3/OGG/FLAC/M4B, збереження `.speechproj` (`--projects-dir`) і блок атрибуції CC BY 4.0.
- підключено Back-ASR до QC-панелі редактора (`POST /ui/studio/qc`, `--features sherpa --asr-model-dir ...`): розпізнавання тейка, CER/WER/RTF; живий smoke з GigaAM — CER/WER 0.000.

- проведено Back-ASR PoC на `sherpa-onnx` (опційний `lilstudio-asr`, feature `sherpa`): українська модель `ElectroUndead/sherpa-onnx-gigaam-ukrainian-ctc-int8` (MIT, 214 MB), 8/8 TTS→ASR кейсів з CER/WER 0.000, RTF 0.285, peak RSS ~268 MB; `TinyASR` не потрібен. Детально: [docs/asr-poc-report.md](docs/asr-poc-report.md).

- перевірено паритет із Python-еталоном `liltts-service` / HF Space: 90/90 текстових кейсів (`python_reference_parity`, golden-фікстура без Python у рантаймі) і 9/9 аудіо-кейсів семпл-до-семпла (різниця лише 80 мс кінцевої тиші). Звіт: [docs/python-parity-report.md](docs/python-parity-report.md).
- реалізовано нативний desktop-клієнт `egui` (`crates/lilstudio-desktop`) із вбудованим локальним `lilstudio-server` на вільному порту `127.0.0.1:0` за замовчуванням; вибір голосу/емоції/швидкості, збереження WAV та `--remote-url`.
- реалізовано Android proxy MVP (`android/`): системний `TextToSpeechService` (`onGetVoices`, 19 голосів, LRU-кеш, `onStop`) із чистим Java HTTP/WAV-клієнтом без Kotlin/React/WebKit/Python; інструкції й live-перевірка на хості — [android/README.md](android/README.md). APK не збирається в цьому середовищі (немає Android SDK/Gradle).

Далі — офлайн Android через ONNX Runtime Mobile (потрібне середовище з Android SDK/Gradle); для порівняння ваг розглянути `mults/mova-asr-uk-citrinet512-int8` (36 MB, BSD-3-Clause).

Архітектурні рішення та критерії приймання:
- [plan-rozrobky-tts-v2.md](plan-rozrobky-tts-v2.md) — дорожня карта
- [tekhnichne-zavdannia-tts-v2.md](tekhnichne-zavdannia-tts-v2.md) — технічне завдання

## Цільова архітектура

- **Акустична модель:** `Morkon/liltts-19-voices-emotional-tts` (`model.onnx` + `model.json`; 19 голосів, 12 емоцій, `speed_per_symbol=true`).
- **Текстовий фронтенд:** `stress_user.txt` + ручні наголоси (`+`, `U+0301`, `U+02C8`) + `lilnormalizer-uk` v11 INT8 + `lilstressor-uk` v17 INT8 + `stress.trie` fallback.
- **Без Python у рантаймі, без клонування голосу.**
- **Веб-студія:** `Axum + Askama + htmx` (перепис з React/Vite).
- **Desktop:** нативний `egui/Slint` з вбудованим локальним сервером.
- **Android:** системний `TextToSpeechService` (proxy MVP) + офлайн через ONNX Runtime Mobile.
- **Back-ASR:** PoC `sherpa-onnx` (українська модель); `TinyASR` лише після PoC.

## Розробка / збірка

Тестова/збіркова машина: `root@192.168.22.146` (Rust + CMake, 16 CPU / 24 GB RAM).

```bash
cargo check --workspace
cargo test --workspace
```

Headless TTS-сервер (автовиявлення моделей у `--models-dir`, підтримка `[speed=...]` та `stress_user.txt`):

```bash
LILSTUDIO_MODELS_DIR=/path/to/models \
LILSTUDIO_STRESS_USER=/path/to/stress_user.txt \
cargo run -p lilstudio-server

curl -X POST http://127.0.0.1:8010/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"Привіт! Замок на горі.","voice":"Boyd","response_format":"wav"}' \
  --output out.wav
```

ONNX intra-op потоків за замовчуванням ~80% логічних ядер (`--threads` / `LILSTUDIO_THREADS`
перевизначає, наприклад `LILSTUDIO_THREADS=4`). Те саме використовується в desktop та ASR QC.

Endpoints: `GET /` (синтез), `GET /ui/studio` (редактор проєкту), `/static/*`, `/ui/synthesize`, `/ui/audio/{id}`, `PUT /ui/stress-user`, `/ui/studio/{import,chapter,role,line/*,chapter/render,export,download/{id},save,qc,events}`, `GET /healthz`, `GET /api/voices`, `GET /api/model`, `GET|PUT /api/stress-user`, `POST /v1/audio/speech` (поля `input`, `voice`, `speed`, `style`, `style_strength`, `response_format`). Docker: `docker compose -f deploy/docker-compose.yml up --build`.

Нативний desktop-клієнт (окремий workspace через важкий GUI-стек `eframe`; без WebKit/Node/Python):

```bash
cd crates/lilstudio-desktop
LILSTUDIO_MODELS_DIR=/path/to/models cargo run --release
# або підключення до вже запущеного сервера:
cargo run --release -- --remote-url http://127.0.0.1:8010
```

Живі smoke-тести з реальними моделями (на тестовій машині):

```bash
LILSTUDIO_MODELS_DIR=/root/liltts-service/models \
LILSTUDIO_STRESS_TRIE=/root/liltts-service/.venv/lib/python3.13/site-packages/ukrainian_word_stress/data/stress.trie \
cargo test --workspace -- --test-threads=1
# з ASR QC (feature sherpa):
LILSTUDIO_ASR_MODEL_DIR=/tmp/lilstudio-asr-models/gigaam-uk-ctc-int8 \
cargo test --workspace --features lilstudio-server/sherpa -- --test-threads=1
```

Ліцензія коду форку: MIT (див. [LICENSE](LICENSE)). Походження й атрибуція всіх компонентів: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
