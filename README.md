# LilStudio

Модульна екосистема українського емоційного синтезу мовлення на базі fork [promin-tts](https://github.com/Karnemorkon/promin-tts) з поетапним видаленням клонування голосу та важких зайвих підсистем.

> **Дисклеймер / Disclaimer:** **LilStudio є незалежним програмним продуктом і не афілійований, не спонсорується та не підтримується автором базових моделей `skypro1111/liltts`, `skypro1111/lilnormalizer-uk` чи `skypro1111/lilstressor-uk`.** Усі права на оригінальні моделі, ваги та датасети належать їхнім законним авторам. Див. [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

## Поточний стан

**Етап 0 (fork + поетапне видалення) — виконано:**
- fork `promin-tts` імпортовано з повною git-історією (`upstream/main` є предком поточної гілки); додано юридичні артефакти (`THIRD_PARTY_LICENSES.md`, дисклеймер); вихідний README збережено в [docs/PROMIN_UPSTREAM_README.md](docs/PROMIN_UPSTREAM_README.md).
- видалено заборонені/зайві шляхи форку: `speech-server` (clone API/UI, React/Vite, старий ASR), `speech-inference` (Gemma-3-270M, `voice_encoder.onnx`, Holos bundle), `speech-asr` (W2V-BERT), `speech-core::custom_voices`, `speech-text::gemma_prep`, Tauri/Node desktop, Python-скрипти та застарілі Dockerfile/compose. Залишено Rust-only ядро для подальшого портування проєктів/експорту (`speech-core`, `speech-text`, `speech-audio`, `speech-export`).
- реалізовано Rust-only пайплайн і headless сервер: `lilstudio-text`, `lilstudio-stress`, `lilstudio-normalizer`, `lilstudio-infer`, `lilstudio-audio`, `lilstudio-pipeline`, `lilstudio-server`.

Далі — веб-студія `Axum + Askama + htmx`, `.speechproj`/експорт, desktop `egui/Slint`, Android, Back-ASR PoC `sherpa-onnx`.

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

Endpoints: `GET /healthz`, `GET /api/voices`, `GET /api/model`, `GET|PUT /api/stress-user`, `POST /v1/audio/speech`. Docker: `docker compose -f deploy/docker-compose.yml up --build`.

Ліцензія коду форку: MIT (див. [LICENSE](LICENSE)). Походження й атрибуція всіх компонентів: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
