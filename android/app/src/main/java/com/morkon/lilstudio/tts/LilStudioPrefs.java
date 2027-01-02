package com.morkon.lilstudio.tts;

import android.content.Context;
import android.content.SharedPreferences;

/** Налаштування proxy-сервера, голосу та емоції (SharedPreferences). */
public final class LilStudioPrefs {
    private static final String NAME = "lilstudio_tts";
    public static final String KEY_URL = "server_url";
    public static final String KEY_VOICE = "voice";
    public static final String KEY_STYLE = "style";
    /** 10.0.2.2 — хост-машина з емулятора; на пристрої вкажіть LAN/VPN IP. */
    public static final String DEFAULT_URL = "http://10.0.2.2:8010";

    private LilStudioPrefs() {}

    private static SharedPreferences prefs(Context ctx) {
        return ctx.getApplicationContext().getSharedPreferences(NAME, Context.MODE_PRIVATE);
    }

    public static String serverUrl(Context ctx) {
        String v = prefs(ctx).getString(KEY_URL, DEFAULT_URL);
        return (v == null || v.trim().isEmpty()) ? DEFAULT_URL : v.trim();
    }

    public static String voice(Context ctx) {
        String v = prefs(ctx).getString(KEY_VOICE, SpeechClient.DEFAULT_VOICE);
        return (v == null || v.trim().isEmpty()) ? SpeechClient.DEFAULT_VOICE : v.trim();
    }

    public static String style(Context ctx) {
        String v = prefs(ctx).getString(KEY_STYLE, "");
        return v == null ? "" : v.trim();
    }

    public static void save(Context ctx, String url, String voice, String style) {
        prefs(ctx).edit()
                .putString(KEY_URL, url == null ? DEFAULT_URL : url.trim())
                .putString(KEY_VOICE, voice == null ? SpeechClient.DEFAULT_VOICE : voice.trim())
                .putString(KEY_STYLE, style == null ? "" : style.trim())
                .apply();
    }
}
