package android.speech.tts;
import java.util.Locale;
import java.util.Set;
public class Voice {
    public static final int QUALITY_HIGH = 400;
    public static final int LATENCY_HIGH = 400;
    public Voice(String name, Locale locale, int quality, int latency,
                 boolean requiresNetworkConnection, Set<String> features) {}
}
