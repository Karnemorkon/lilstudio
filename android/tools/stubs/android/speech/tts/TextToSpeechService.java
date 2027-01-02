package android.speech.tts;
import android.app.Activity;
import java.util.List;
public abstract class TextToSpeechService extends Activity {
    protected abstract String[] onGetLanguage();
    protected abstract int onIsLanguageAvailable(String lang, String country, String variant);
    protected abstract int onLoadLanguage(String lang, String country, String variant);
    protected abstract void onStop();
    protected abstract void onSynthesizeText(SynthesisRequest request, SynthesisCallback callback);
    public List<Voice> onGetVoices() { return java.util.Collections.emptyList(); }
}
