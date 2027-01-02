package com.morkon.lilstudio.tts;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;

/**
 * Мережевий клієнт proxy-режиму Android: GET /healthz, GET /api/voices,
 * POST /v1/audio/speech (WAV, 24 кГц mono PCM16). Тільки JDK-класи.
 */
public final class SpeechClient {
    public static final int DEFAULT_CONNECT_MS = 3000;
    public static final int DEFAULT_READ_MS = 30000;
    public static final String DEFAULT_VOICE = "Siren";

    /** 19 голосів базової моделі Morkon/liltts-19-voices-emotional-tts. */
    public static final String[] VOICES = {
        "Siren", "Boyd", "alt", "mezzo_warm", "mezzo_sharp", "soprano_bright",
        "bass_deep", "tenor_drama", "tenor_bright", "girl", "boy",
        "child_young", "child_older", "female_young", "female_mature", "female_old",
        "male_young", "male_mature", "male_old"
    };

    private SpeechClient() {}

    public static final class Response {
        public final int status;
        public final byte[] body;

        public Response(int status, byte[] body) {
            this.status = status;
            this.body = body;
        }

        public boolean ok() {
            return status >= 200 && status < 300;
        }

        public String text() {
            return new String(body, StandardCharsets.UTF_8);
        }
    }

    public static Response get(String baseUrl, String path, int connectMs, int readMs) throws IOException {
        HttpURLConnection conn = open(baseUrl, path, "GET", null, connectMs, readMs);
        try {
            return read(conn);
        } finally {
            conn.disconnect();
        }
    }

    public static Response synthesize(String baseUrl, String text, String voice, float speed,
                                      String style, int connectMs, int readMs) throws IOException {
        HttpURLConnection conn = openSynthesis(baseUrl, text, voice, speed, style, connectMs, readMs);
        try {
            return read(conn);
        } finally {
            conn.disconnect();
        }
    }

    /** Відкрити запит окремо, щоб `onStop()` міг перервати його через disconnect(). */
    public static HttpURLConnection openSynthesis(String baseUrl, String text, String voice,
                                                  float speed, String style,
                                                  int connectMs, int readMs) throws IOException {
        return open(baseUrl, "/v1/audio/speech", "POST",
                speechJson(text, voice, speed, style), connectMs, readMs);
    }

    public static Response read(HttpURLConnection conn) throws IOException {
        int status = conn.getResponseCode();
        InputStream in = status >= 400 ? conn.getErrorStream() : conn.getInputStream();
        byte[] body = in == null ? new byte[0] : readAll(in);
        return new Response(status, body);
    }

    private static HttpURLConnection open(String baseUrl, String path, String method,
                                          String json, int connectMs, int readMs) throws IOException {
        String root = baseUrl == null ? "" : baseUrl.trim();
        while (root.endsWith("/")) {
            root = root.substring(0, root.length() - 1);
        }
        URL url = new URL(root + path);
        HttpURLConnection conn = (HttpURLConnection) url.openConnection();
        conn.setRequestMethod(method);
        conn.setConnectTimeout(connectMs);
        conn.setReadTimeout(readMs);
        conn.setInstanceFollowRedirects(false);
        if (json != null) {
            conn.setDoOutput(true);
            conn.setRequestProperty("Content-Type", "application/json; charset=utf-8");
            byte[] bytes = json.getBytes(StandardCharsets.UTF_8);
            conn.setFixedLengthStreamingMode(bytes.length);
            OutputStream out = conn.getOutputStream();
            try {
                out.write(bytes);
            } finally {
                out.close();
            }
        }
        return conn;
    }

    public static byte[] readAll(InputStream in) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buf = new byte[8192];
        int n;
        while ((n = in.read(buf)) >= 0) {
            out.write(buf, 0, n);
        }
        return out.toByteArray();
    }

    public static String speechJson(String text, String voice, float speed, String style) {
        StringBuilder sb = new StringBuilder(128);
        sb.append("{\"input\":").append(quote(text));
        String v = (voice == null || voice.trim().isEmpty()) ? DEFAULT_VOICE : voice.trim();
        sb.append(",\"voice\":").append(quote(v));
        sb.append(",\"response_format\":\"wav\"");
        if (speed > 0f) {
            sb.append(",\"speed\":").append(String.format(java.util.Locale.ROOT, "%.3f", speed));
        }
        if (style != null && !style.trim().isEmpty()) {
            sb.append(",\"style\":").append(quote(style.trim()));
        }
        sb.append('}');
        return sb.toString();
    }

    public static String quote(String s) {
        StringBuilder sb = new StringBuilder(s.length() + 2);
        sb.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"': sb.append("\\\""); break;
                case '\\': sb.append("\\\\"); break;
                case '\n': sb.append("\\n"); break;
                case '\r': sb.append("\\r"); break;
                case '\t': sb.append("\\t"); break;
                default:
                    if (c < 0x20) {
                        sb.append(String.format(java.util.Locale.ROOT, "\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
            }
        }
        sb.append('"');
        return sb.toString();
    }

    public static String shortError(byte[] body) {
        String s = new String(body, StandardCharsets.UTF_8).replaceAll("\\s+", " ").trim();
        return s.length() > 240 ? s.substring(0, 240) : s;
    }
}
