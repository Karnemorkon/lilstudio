package android.widget;
import android.content.Context;
import android.view.View;
public class Button extends TextView implements View.OnClickListener {
    public Button(Context c) { super(c); }
    public void setOnClickListener(OnClickListener l) {}
    public void onClick(View v) {}
}
