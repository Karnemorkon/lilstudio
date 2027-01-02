# LilStudio Android (MVP: системний `TextToSpeechService` proxy)

Нативний Android-модуль без Kotlin/React/WebKit/Python/Node: лише Android SDK + JDK `HttpURLConnection`.
Движок реєструється як системний TTS (`android.intent.action.TTS_SERVICE`), тому працює в будь-якому застосунку, що використовує `TextToSpeech`, та підтримує 19 голосів і українську локаль `ukr_UKR`.

## Архітектура

| Файл | Призначення |
| --- | --- |
| `LilStudioTtsService.java` | `TextToSpeechService`: `onGetVoices`, `onLoadLanguage`, `onSynthesizeText`, `onStop`, LRU-кеш на 16 записів, потокова передача PCM16 через `SynthesisCallback` |
| `SpeechClient.java` | HTTP-клієнт `/healthz`, `/api/voices`, `POST /v1/audio/speech` (JSON з escape-уванням, `response_format=wav`) |
| `WavPcm.java` | Парсер RIFF/WAVE → mono PCM16 + sampleRate |
| `LilStudioPrefs.java` | `SharedPreferences`: URL сервера, голос, емоція/мікс |
| `SettingsActivity.java` | Налаштування URL/голосу/емоції, перевірка `/healthz` + `/api/voices`, перехід до системних TTS-налаштувань |
| `AndroidManifest.xml`, `res/xml/tts_engine.xml` | Реєстрація TTS-движка й activity налаштувань |

## Підключення

1. Запустіть `lilstudio-server` у LAN/VPN (`--host 0.0.0.0`), напр. на `192.168.22.146:8010`.
2. Відкрийте застосунок **LilStudio TTS** → вкажіть `http://<IP-сервера>:8010`, виберіть голос і (опційно) емоцію/мікс (напр. `радість:0.8`), натисніть «Зберегти» та «Перевірити».
3. У системі: **Налаштування → Мова та введення → Синтез мовлення → LilStudio (proxy)**.
4. У емуляторі хост-машина доступна як `10.0.2.2`; на фізичному пристрої — реальна LAN/VPN адреса. Дозволи `INTERNET` і `usesCleartextTraffic="true"` для HTTP уже включені в маніфест.

Важливо: у proxy-режимі потрібна мережа до сервера; дані тексту надсилаються на вказаний вами сервер. Голос клонувати неможливо — доступні лише 19 базових голосів.

## Перевірка без Android SDK

У цьому середовищі немає Android SDK/Gradle, тому APK не збирається. Для перевірки логіки є мінімальні API-stubs (`tools/stubs/`) і живий smoke чистого Java-ядра:

```bash
LILSTUDIO_URL=http://127.0.0.1:8011 bash android/tools/check_java.sh
```

Скрипт компілює **всі** Java-файли модуля (включно з Activity/Service) проти stub-ів Android API та запускає `VerifyClient` проти реального `lilstudio-server`: `/healthz`, 19 голосів `/api/voices`, escape-ування JSON, синтез із `style` і парсинг WAV `24000 Hz mono PCM16`.

Повну збірку APK можна виконати в середовищі з Android SDK 35 + Gradle 8.7 (наприклад, Android Studio відкриває `android/` як окремий проєкт).

## Наступний крок: офлайн `ONNX Runtime Mobile`

Після наявності Android SDK/Gradle:
1. Додати нативний `.so` `onnxruntime-mobile` (Apache-2.0) через JNI + `app/src/main/jniLibs/{arm64-v8a,armeabi-v7a}`.
2. Перенести текстовий фронтенд (`lilstudio-text`/`lilstressor`/`lilnormalizer`) та ONNX-інференс у Rust-бібліотеку для Android (`cargo ndk`), або мінімальний JNI-шар поверх `lilstudio-pipeline`.
3. Почати з компактної моделі ASR/QC: `mults/mova-asr-uk-citrinet512-int8` (36 MB, BSD-3-Clause, 16 кГц) для порівняння з основною GigaAM (214 MB, MIT).
4. Зберегти proxy як fallback, коли офлайн-моделі немає на пристрої.

Атрибуція базових моделей і голосів: див. кореневий [THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md) та дисклеймер неафілійованості.
