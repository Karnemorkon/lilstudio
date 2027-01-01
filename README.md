# LilStudio

Модульна екосистема українського емоційного синтезу мовлення на базі fork [promin-tts](https://github.com/Karnemorkon/promin-tts) з поетапним видаленням клонування голосу та важких зайвих підсистем.

> **Дисклеймер / Disclaimer:** **LilStudio є незалежним програмним продуктом і не афілійований, не спонсорується та не підтримується автором базових моделей `skypro1111/liltts`, `skypro1111/lilnormalizer-uk` чи `skypro1111/lilstressor-uk`.** Усі права на оригінальні моделі, ваги та датасети належать їхнім законним авторам. Див. [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

## Поточний стан

**Етап 0 (bootstrap):** fork `promin-tts` імпортовано; додано юридичні артефакти (`THIRD_PARTY_LICENSES.md`, дисклеймер); вихідний README збережено в [docs/PROMIN_UPSTREAM_README.md](docs/PROMIN_UPSTREAM_README.md). Далі — поетапне перейменування/очищення та реалізація контракту `liltts`.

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
cargo check
cargo test
```

Ліцензія коду форку: MIT (див. [LICENSE](LICENSE)). Походження й атрибуція всіх компонентів: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
