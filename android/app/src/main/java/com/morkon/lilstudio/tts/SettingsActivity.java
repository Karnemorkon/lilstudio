package com.morkon.lilstudio.tts;

import android.app.Activity;
import android.content.Intent;
import android.os.Bundle;
import android.provider.Settings;
import android.view.ViewGroup;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Spinner;
import android.widget.TextView;

import java.io.IOException;

/** Налаштування сервера/голосу + перевірка з'єднання та системний вибір TTS. */
public class SettingsActivity extends Activity {
    private EditText urlField;
    private Spinner voiceSpinner;
    private EditText styleField;
    private TextView statusView;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setTitle("LilStudio TTS (proxy)");

        ScrollView scroll = new ScrollView(this);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        int pad = 24;
        root.setPadding(pad, pad, pad, pad);
        scroll.addView(root, new ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
        setContentView(scroll);

        addLabel(root, "Адреса сервера LilStudio (LAN/VPN, HTTP)");
        urlField = new EditText(this);
        urlField.setSingleLine(true);
        urlField.setText(LilStudioPrefs.serverUrl(this));
        root.addView(urlField);

        addLabel(root, "Голос (19 голосів)");
        voiceSpinner = new Spinner(this);
        ArrayAdapter<String> adapter = new ArrayAdapter<>(this,
                android.R.layout.simple_spinner_item, SpeechClient.VOICES);
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        voiceSpinner.setAdapter(adapter);
        String voice = LilStudioPrefs.voice(this);
        for (int i = 0; i < SpeechClient.VOICES.length; i++) {
            if (SpeechClient.VOICES[i].equals(voice)) {
                voiceSpinner.setSelection(i);
                break;
            }
        }
        root.addView(voiceSpinner);

        addLabel(root, "Емоція / мікс (необов'язково, напр. радість:0.8)");
        styleField = new EditText(this);
        styleField.setSingleLine(true);
        styleField.setText(LilStudioPrefs.style(this));
        root.addView(styleField);

        Button save = new Button(this);
        save.setText("Зберегти");
        save.setOnClickListener(v -> {
            LilStudioPrefs.save(this, urlField.getText().toString(),
                    (String) voiceSpinner.getSelectedItem(), styleField.getText().toString());
            statusView.setText("Збережено. Відкрийте «Налаштування → Мова та введення → Синтез мовлення».");
        });
        root.addView(save);

        Button check = new Button(this);
        check.setText("Перевірити /healthz і /api/voices");
        check.setOnClickListener(v -> checkServer());
        root.addView(check);

        Button system = new Button(this);
        system.setText("Системні налаштування TTS");
        system.setOnClickListener(v -> startActivity(new Intent(Settings.ACTION_TTS_SETTINGS)));
        root.addView(system);

        statusView = new TextView(this);
        statusView.setPadding(0, 20, 0, 0);
        statusView.setText("Перевірте, що lilstudio-сервер запущений у тій самій мережі.");
        root.addView(statusView);

        TextView attribution = new TextView(this);
        attribution.setPadding(0, 24, 0, 0);
        attribution.setText("LilStudio — незалежний проєкт, не афілійований із skypro1111/liltts. "
                + "Базові голоси Siren/Boyd: skypro1111/ukrainian_emotional_dataset (CC BY 4.0); "
                + "модель Morkon/liltts-19-voices-emotional-tts (MIT). Без клонування голосу.");
        root.addView(attribution);
    }

    private void addLabel(LinearLayout root, String text) {
        TextView label = new TextView(this);
        label.setPadding(0, 16, 0, 4);
        label.setText(text);
        root.addView(label);
    }

    private void checkServer() {
        String url = urlField.getText().toString().trim();
        statusView.setText("Перевірка…");
        new Thread(() -> {
            String result;
            try {
                SpeechClient.Response health = SpeechClient.get(url, "/healthz", 3000, 5000);
                SpeechClient.Response voices = SpeechClient.get(url, "/api/voices", 3000, 5000);
                if (!health.ok() || !voices.ok()) {
                    result = "Помилка: HTTP " + health.status + " / " + voices.status;
                } else {
                    result = "OK: " + SpeechClient.shortError(health.body);
                }
            } catch (IOException e) {
                result = "Немає зв'язку: " + e.getMessage();
            }
            final String msg = result;
            runOnUiThread(() -> statusView.setText(msg));
        }, "lilstudio-check").start();
    }
}
