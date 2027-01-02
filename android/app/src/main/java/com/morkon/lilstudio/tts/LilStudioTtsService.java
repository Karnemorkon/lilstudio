package com.morkon.lilstudio.tts;

import android.annotation.SuppressLint;
import android.media.AudioFormat;
import android.speech.tts.SynthesisCallback;
import android.speech.tts.SynthesisRequest;
import android.speech.tts.TextToSpeech;
import android.speech.tts.TextToSpeechService;
import android.speech.tts.Voice;
import android.util.LruCache;
import android.util.Log;

import java.io.IOException;
import java.net.HttpURLConnection;
import java.net.SocketTimeoutException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Системний TTS-движок LilStudio (proxy MVP).
 * Пересилає текст на `/v1/audio/speech` домашнього сервера, розбирає WAV
 * і віддає PCM16 через Android TextToSpeechService. Без Python/Node/WebKit.
 */
public class LilStudioTtsService extends TextToSpeechService {
    private static final String TAG = "LilStudioTts";
    private static final String[] LANGUAGE = {"ukr", "UKR", ""};
    private static final int CACHE_ENTRIES = 16;

    private static final class Audio {
        final int sampleRate;
        final byte[] pcm16;

        Audio(int sampleRate, byte[] pcm16) {
            this.sampleRate = sampleRate;
            this.pcm16 = pcm16;
        }
    }

    private final LruCache<String, Audio> cache = new LruCache<>(CACHE_ENTRIES);
    private final AtomicReference<HttpURLConnection> active = new AtomicReference<>();
    private final AtomicBoolean stopped = new AtomicBoolean();

    @Override
    public void onCreate() {
        super.onCreate();
        Log.i(TAG, "LilStudio TTS proxy engine created");
    }

    @Override
    protected String[] onGetLanguage() {
        return LANGUAGE.clone();
    }

    @SuppressLint("DefaultLocale")
    @Override
    protected int onIsLanguageAvailable(String lang, String country, String variant) {
        if (lang == null || !(lang.equalsIgnoreCase("ukr") || lang.equalsIgnoreCase("uk"))) {
            return TextToSpeech.LANG_NOT_SUPPORTED;
        }
        if (country == null || country.isEmpty()) {
            return TextToSpeech.LANG_AVAILABLE;
        }
        if (country.equalsIgnoreCase("UKR") || country.equalsIgnoreCase("UA")) {
            return TextToSpeech.LANG_COUNTRY_AVAILABLE;
        }
        return TextToSpeech.LANG_AVAILABLE;
    }

    @Override
    protected int onLoadLanguage(String lang, String country, String variant) {
        return onIsLanguageAvailable(lang, country, variant);
    }

    @Override
    public List<Voice> onGetVoices() {
        Locale uk = new Locale("uk", "UKR");
        List<Voice> out = new ArrayList<>(SpeechClient.VOICES.length);
        for (String name : SpeechClient.VOICES) {
            out.add(new Voice(name, uk, Voice.QUALITY_HIGH, Voice.LATENCY_HIGH,
                    true, Collections.<String>emptySet()));
        }
        return out;
    }

    @Override
    protected void onStop() {
        stopped.set(true);
        HttpURLConnection conn = active.getAndSet(null);
        if (conn != null) {
            conn.disconnect();
        }
    }

    @Override
    protected void onSynthesizeText(SynthesisRequest request, SynthesisCallback callback) {
        stopped.set(false);
        String text = request.getText();
        if (text == null || text.trim().isEmpty()) {
            callback.error(TextToSpeech.ERROR_INVALID_REQUEST);
            callback.done();
            return;
        }
        String voice = request.getVoiceName();
        if (voice == null || voice.isEmpty()) {
            voice = LilStudioPrefs.voice(this);
        }
        float speed = request.getSpeechRate() / 100.0f;
        if (!(speed >= 0.25f && speed <= 4.0f)) {
            speed = 1.0f;
        }
        String style = LilStudioPrefs.style(this);
        String key = text + "\u0000" + voice + "\u0000" + speed + "\u0000" + style;

        Audio audio = cache.get(key);
        if (audio == null) {
            HttpURLConnection conn = null;
            try {
                conn = SpeechClient.openSynthesis(
                        LilStudioPrefs.serverUrl(this), text, voice, speed, style,
                        SpeechClient.DEFAULT_CONNECT_MS, SpeechClient.DEFAULT_READ_MS);
                active.set(conn);
                if (stopped.get()) {
                    conn.disconnect();
                    callback.error(TextToSpeech.ERROR_SERVICE);
                    callback.done();
                    return;
                }
                SpeechClient.Response resp = SpeechClient.read(conn);
                if (!resp.ok()) {
                    Log.w(TAG, "HTTP " + resp.status + ": " + SpeechClient.shortError(resp.body));
                    callback.error(mapError(resp.status));
                    callback.done();
                    return;
                }
                WavPcm wav = WavPcm.parse(resp.body);
                audio = new Audio(wav.sampleRate, wav.pcm16);
                cache.put(key, audio);
            } catch (SocketTimeoutException e) {
                Log.w(TAG, "timeout: " + e.getMessage());
                callback.error(TextToSpeech.ERROR_NETWORK_TIMEOUT);
                callback.done();
                return;
            } catch (IOException e) {
                Log.w(TAG, "network error: " + e.getMessage());
                callback.error(TextToSpeech.ERROR_NETWORK);
                callback.done();
                return;
            } finally {
                if (conn != null) {
                    active.compareAndSet(conn, null);
                }
            }
        }

        int started = callback.start(audio.sampleRate, AudioFormat.ENCODING_PCM_16BIT, 1);
        if (started == TextToSpeech.SUCCESS && !stopped.get()) {
            int maxBuffer = callback.getMaxBufferSize();
            int chunk = Math.max(2, Math.min(maxBuffer <= 0 ? 8192 : maxBuffer, 8192)) & ~1;
            byte[] pcm = audio.pcm16;
            for (int off = 0; off + 2 <= pcm.length; off += chunk) {
                if (stopped.get()) {
                    break;
                }
                int len = Math.min(chunk, pcm.length - off) & ~1;
                if (len <= 0) {
                    break;
                }
                if (callback.audioAvailable(pcm, off, len) != TextToSpeech.SUCCESS) {
                    break;
                }
            }
        }
        // Контракт SynthesisCallback: done() обов'язковий після start() або error().
        callback.done();
    }

    private static int mapError(int status) {
        if (status == 400 || status == 413 || status == 422) {
            return TextToSpeech.ERROR_INVALID_REQUEST;
        }
        if (status == 503 || status == 504) {
            return TextToSpeech.ERROR_NETWORK_TIMEOUT;
        }
        return TextToSpeech.ERROR_NETWORK;
    }
}
