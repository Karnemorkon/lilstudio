package com.morkon.lilstudio.tts;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;

/**
 * Мінімальний парсер WAV (PCM16 mono), який повертає сервер `/v1/audio/speech`.
 * Тільки JDK-класи — перевіряється на хості без Android SDK.
 */
public final class WavPcm {
    public final int sampleRate;
    public final int channels;
    public final int bitsPerSample;
    /** Чисті PCM16-семапли у рідному порядку байтів сервера (little-endian). */
    public final byte[] pcm16;

    private WavPcm(int sampleRate, int channels, int bitsPerSample, byte[] pcm16) {
        this.sampleRate = sampleRate;
        this.channels = channels;
        this.bitsPerSample = bitsPerSample;
        this.pcm16 = pcm16;
    }

    public static WavPcm parse(byte[] wav) throws IOException {
        if (wav == null || wav.length < 44) {
            throw new IOException("WAV занадто короткий");
        }
        ByteBuffer b = ByteBuffer.wrap(wav).order(ByteOrder.LITTLE_ENDIAN);
        if (!"RIFF".equals(ascii(b, 0, 4)) || !"WAVE".equals(ascii(b, 8, 4))) {
            throw new IOException("очікується RIFF/WAVE");
        }
        int fmtChunks = 0;
        int sampleRate = 0;
        int channels = 0;
        int bits = 0;
        byte[] data = null;
        int offset = 12;
        while (offset + 8 <= wav.length) {
            String id = ascii(b, offset, 4);
            long size = b.getInt(offset + 4) & 0xFFFFFFFFL;
            int payload = offset + 8;
            if (size > wav.length - payload) {
                size = wav.length - payload; // допускаємо data-чанк без точного розміру
            }
            if ("fmt ".equals(id)) {
                if (size < 16) {
                    throw new IOException("короткий fmt-чанк");
                }
                int format = b.getShort(payload) & 0xFFFF;
                if (format != 1) {
                    throw new IOException("непідтримуваний WAV format=" + format);
                }
                channels = b.getShort(payload + 2) & 0xFFFF;
                sampleRate = b.getInt(payload + 4);
                bits = b.getShort(payload + 14) & 0xFFFF;
                fmtChunks++;
            } else if ("data".equals(id)) {
                data = new byte[(int) size];
                System.arraycopy(wav, payload, data, 0, (int) size);
            }
            int next = payload + (int) size + ((int) size & 1);
            if (next <= offset) {
                break;
            }
            offset = next;
        }
        if (fmtChunks == 0 || data == null) {
            throw new IOException("у WAV немає fmt або data чанка");
        }
        if (channels != 1 || bits != 16 || sampleRate <= 0) {
            throw new IOException("очікується mono PCM16, отримано "
                    + channels + "ch " + bits + "bit " + sampleRate + "Hz");
        }
        return new WavPcm(sampleRate, channels, bits, data);
    }

    private static String ascii(ByteBuffer b, int offset, int len) {
        byte[] out = new byte[len];
        for (int i = 0; i < len; i++) {
            out[i] = b.get(offset + i);
        }
        return new String(out, StandardCharsets.US_ASCII);
    }
}
