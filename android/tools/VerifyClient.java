import com.morkon.lilstudio.tts.SpeechClient;
import com.morkon.lilstudio.tts.WavPcm;

import java.io.IOException;

/** Хост-перевірка точної Java-реалізації клієнта Android проти живого lilstudio-server. */
public final class VerifyClient {
    private static void check(boolean cond, String msg) {
        if (!cond) {
            throw new AssertionError(msg);
        }
    }

    public static void main(String[] args) throws IOException {
        String url = args.length > 0 ? args[0] : "http://127.0.0.1:8010";

        SpeechClient.Response health = SpeechClient.get(url, "/healthz", 3000, 5000);
        check(health.ok(), "/healthz HTTP " + health.status);
        check(health.text().contains("\"engine\":\"lilstudio-onnx\""), "health engine");

        SpeechClient.Response voices = SpeechClient.get(url, "/api/voices", 3000, 5000);
        check(voices.ok(), "/api/voices HTTP " + voices.status);
        for (String v : SpeechClient.VOICES) {
            check(voices.text().contains("\"" + v + "\""), "voice missing: " + v);
        }

        String json = SpeechClient.speechJson("Привіт! \"Замок\"\nна горі.", "Boyd", 0.9f, "радість:0.7");
        check(json.contains("\\\"Замок\\\"") && json.contains("\\n"), "JSON escaping");
        check(json.contains("\"speed\":0.900"), "speed formatting");

        SpeechClient.Response synth = SpeechClient.synthesize(
                url, "Привіт! Замок на горі.", "Boyd", 0.9f, "радість:0.7", 3000, 30000);
        check(synth.ok(), "/v1/audio/speech HTTP " + synth.status + ": "
                + SpeechClient.shortError(synth.body));
        WavPcm wav = WavPcm.parse(synth.body);
        check(wav.sampleRate == 24000, "sampleRate=" + wav.sampleRate);
        check(wav.channels == 1 && wav.bitsPerSample == 16, "expected mono PCM16");
        check(wav.pcm16.length > 1000 && wav.pcm16.length % 2 == 0,
                "pcm16 bytes=" + wav.pcm16.length);

        boolean rejected = false;
        try {
            WavPcm.parse("not a wav".getBytes("US-ASCII"));
        } catch (IOException expected) {
            rejected = true;
        }
        check(rejected, "WavPcm must reject invalid input");

        System.out.printf("VerifyClient OK: health=%d voices=%d pcm=%d bytes @%dHz%n",
                health.status, SpeechClient.VOICES.length, wav.pcm16.length, wav.sampleRate);
    }
}
