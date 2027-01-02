package android.view;
public class View {
    public interface OnClickListener { void onClick(View v); }
    public static class LayoutParams {
        public static final int MATCH_PARENT = -1;
        public LayoutParams(int w, int h) {}
    }
}
