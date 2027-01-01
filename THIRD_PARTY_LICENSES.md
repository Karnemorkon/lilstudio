# Third-Party Licenses and Attribution — LilStudio

Цей файл фіксує походження та ліцензії компонентів, моделей, даних і референсів, на яких базується **LilStudio**.

**Важливо:** LilStudio є незалежним програмним продуктом і **не афілійований** з автором базових моделей `skypro1111/liltts`, `skypro1111/lilnormalizer-uk`, `skypro1111/lilstressor-uk` чи іншими сторонніми авторами. MIT/Apache-2.0 на код чи ваги не є автоматичним дозволом на використання конкретних людських голосів чи даних без дотримання їхніх окремих умов та атрибуції.

---

## 1. Кодова база та похідні проєкти

| Компонент | Джерело | Ліцензія | Використання в LilStudio |
| :--- | :--- | :--- | :--- |
| `promin-tts` | https://github.com/Karnemorkon/promin-tts | MIT | База форку: Axum, ONNX Runtime, проєкти/експорт/аудіо/серверна інфраструктура (поетапне очищення) |
| `holos-tts-core` | https://github.com/Karnemorkon/holos-tts-core | MIT | ідеї/портування текстового пайплайну, `stress_user.txt`, механізм ручного наголосу |
| `skypro1111/liltts` (код) | https://github.com/skypro1111/liltts | Apache-2.0 | Еталонний фронтенд/контракт `model.json`, правила розмітки, довідкові реалізації |
| `ort` (ONNX Runtime bindings) | https://github.com/pykeio/ort | MIT | ONNX Runtime inference |
| `askama`, `askama_web` | https://github.com/askama-rs/askama | MIT OR Apache-2.0 | серверні HTML-шаблони веб-студії |
| `htmx` v2.0.4 (`crates/lilstudio-server/assets/htmx.min.js`) | https://htmx.org | Zero-Clause BSD (0BSD) | локально вбудований JS для htmx-запитів, без CDN/Node |
| `eframe`, `egui`, `egui_glow`, `egui-winit` v0.38.1 | https://github.com/emilk/egui | MIT OR Apache-2.0 | нативний desktop-клієнт (`crates/lilstudio-desktop`, glow + X11/Wayland), без WebKit/Node |
| `sherpa-onnx`, `sherpa-onnx-sys` v2.0.4 | https://github.com/k2-fsa/sherpa-onnx | Apache-2.0 | опційний Back-ASR PoC (`lilstudio-asr`, feature `sherpa`); статична нативна бібліотека завантажується на етапі збірки |
| Інші Rust-залежності | див. `Cargo.lock` | сумісні з комерційним використанням (MIT / Apache-2.0 / BSD тощо) | див. маніфести крейтів |

---

## 2. Ваги акустичної моделі

| Компонент | Джерело | Ліцензія | Примітка |
| :--- | :--- | :--- | :--- |
| `skypro1111/liltts` (ваги v2, 2 голоси) | https://huggingface.co/skypro1111/liltts | MIT | Базова модель SmallFlow + Vocos, 24 кГц, 16.8M параметрів |
| `Morkon/liltts-19-voices-emotional-tts` (`model.onnx`, `model.json`, `inference.pt`) | https://huggingface.co/Morkon/liltts-19-voices-emotional-tts | MIT | Похідна модель: донавчання + 17 додаткових тембрів; див. повний ланцюг у `THIRD_PARTY_LICENSES.md` репозиторію моделі |

### Походження 17 додаткових тембрів (обов’язково враховувати при публікації)
- **2 базові голоси** `Siren`, `Boyd` походять із датасету `skypro1111/ukrainian_emotional_dataset` (**CC BY 4.0**) і ваг `skypro1111/liltts` (**MIT**).
- **17 тембрів** отримано перенесенням тембру **OpenVoice V2** (MIT) з векторів `tgt_se`, побудованих на референсах із **Mozilla Common Voice 27.0 — Ukrainian (CC0-1.0)**, через HolosTTS-референси; аудіо HolosTTS слугувало **виключно референсом тембру**, не навчальною ціллю.
- Детальна таблиця походження та обов’язкової атрибуції: https://huggingface.co/Morkon/liltts-19-voices-emotional-tts/blob/main/THIRD_PARTY_LICENSES.md

---

## 3. Датасети й атрибуція аудіо

| Ресурс | Ліцензія | Обов’язкова атрибуція / умови |
| :--- | :--- | :--- |
| `skypro1111/ukrainian_emotional_dataset` | **CC BY 4.0** | Вказувати джерело, посилання на ліцензію та зміни, якщо публікуєте похідне аудіо/матеріали, що використовують голоси `Siren`/`Boyd` |
| Mozilla Common Voice 27.0 — Ukrainian | **CC0-1.0** | Атрибуція не вимагається ліцензією, але рекомендована |
| HolosTTS / `patriotyk/HolosTTS` (референси тембру) | MIT (код/ваги), окремі умови на дикторські голоси | Використовувались лише як проміжні темброві референси; не є навчальними цілями |

### Рекомендований рядок атрибуції для описів відео/подкастів
> Ukrainian TTS: `Morkon/liltts-19-voices-emotional-tts` (based on `skypro1111/liltts`, MIT; emotional voices dataset `skypro1111/ukrainian_emotional_dataset`, CC BY 4.0). LilStudio is an independent project, not affiliated with `skypro1111/liltts`.

---

## 4. Допоміжні текстові моделі

| Компонент | Джерело | Ліцензія | Примітка |
| :--- | :--- | :--- | :--- |
| `lilnormalizer-uk` v11 INT8 | https://huggingface.co/skypro1111/lilnormalizer-uk ; INT8 у https://huggingface.co/Morkon/holos-native-models | Ваги Apache-2.0 (INT8-похідна з `NOTICE.md`), код MIT | Вербалізація чисел/дат/абревіатур, 3 ONNX-графи |
| `lilstressor-uk` v17 INT8 | https://huggingface.co/skypro1111/lilstressor-uk ; INT8 у https://huggingface.co/Morkon/holos-native-models | Ваги Apache-2.0 (INT8-похідна з `NOTICE.md`), код MIT | Контекстний наголос |
| `stress.trie` / `ukrainian-word-stress` | https://github.com/patriotyk/ukrainian-word-stress | MIT | Словниковий фолбек наголошення |

---

## 5. Опційні компоненти (не входять у базовий MVP)

| Компонент | Призначення | Ліцензія (перевірити перед увімкненням) |
| :--- | :--- | :--- |
| `ElectroUndead/sherpa-onnx-gigaam-ukrainian-ctc-int8` (похідна `asfberlin/fast-ukrainian-asr` / `salute-developers/GigaAM`) | Ukrainian Back-ASR PoC (`model.int8.onnx`, 214.3 MB, `nemo_ctc`) | **MIT** (ваги й код); навчальні дані `Yehor/broadcast-speech-uk` та Common Voice 22 Ukrainian — перевіряти окремо при публікації похідних даних | Див. [docs/asr-poc-report.md](docs/asr-poc-report.md) |
| `mults/mova-asr-uk-citrinet512-int8` (36 MB, BSD-3-Clause) | альтернативна компактна українська CTC-модель для мобільного профілю | BSD-3-Clause | не вибрана як основна для PoC (менша точність на українській за GigaAM) |
| `sherpa-onnx-moonshine-base-uk-quantized-2026-02-27` (135 MB) | Moonshine v2 base uk | **Moonshine AI Community License (некомерційна, обмеження за виручкою та атрибуція «Powered by Moonshine AI»)** | **відхилена** як основний бекенд через некомерційні обмеження |
| `TinyASR` | резервний Back-ASR | не інтегровано | **не потрібен**: PoC `sherpa-onnx` пройшов критерії |
| ONNX Runtime Mobile / XNNPACK | Android offline inference | MIT / Apache-2.0 (залежно від дистрибутива) |

---

## 6. Етичні обмеження

- Забороняється використовувати LilStudio для імітації конкретних реальних осіб без їхньої явної згоди.
- Забороняється використовувати синтезоване мовлення для дезінформації.
- Публікуючи аудіо з голосами `Siren`/`Boyd` або похідними від `ukrainian_emotional_dataset`, дотримуйтесь вимог атрибуції **CC BY 4.0**.
