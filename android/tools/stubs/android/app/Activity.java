package android.app;
import android.content.Context;
import android.view.View;
public class Activity extends Context {
    protected void onCreate() {}
    protected void onCreate(android.os.Bundle b) {}
    public void setContentView(View v) {}
    public void setTitle(CharSequence t) {}
    public void runOnUiThread(Runnable r) { r.run(); }
}
