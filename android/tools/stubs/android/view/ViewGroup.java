package android.view;
public class ViewGroup extends View {
    public static class LayoutParams extends View.LayoutParams {
        public LayoutParams(int w, int h) { super(w, h); }
    }
    public void addView(View v) {}
    public void addView(View v, ViewGroup.LayoutParams p) {}
}
