// The window: WebView2 over the page in ui\, with the page drawing the title bar. The custom frame
// follows Project Neptune VI's WindowsHost (GPL-3.0-or-later): the caption is taken away with
// WM_NCCALCSIZE, the rest of the frame stays so edges resize and Windows draws the shadow.
using System.Runtime.InteropServices;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

namespace VictoryLauncher;

sealed class MainForm : Form
{
    readonly WebView2 view = new();
    readonly Bridge bridge;
    bool customFrame;

    public MainForm()
    {
        Text = "VIctory NVIDIA";
        try { Icon = new Icon(Path.Combine(AppContext.BaseDirectory, "app.ico")); } catch { }
        BackColor = Color.FromArgb(0x0B, 0x0E, 0x13);
        view.Dock = DockStyle.Fill;
        view.DefaultBackgroundColor = BackColor;
        Controls.Add(view);
        bridge = new Bridge(this);
        Load += async (_, _) => await InitAsync();
        FormClosing += (_, _) => bridge.Dispose();
    }

    protected override void OnHandleCreated(EventArgs e)
    {
        base.OnHandleCreated(e);
        FitToScreen();
        try
        {
            int dark = 1, edge = 0x00130E0B;   // #0B0E13 as 0x00BBGGRR
            DwmSetWindowAttribute(Handle, 20, ref dark, 4);
            DwmSetWindowAttribute(Handle, 34, ref edge, 4);
            DwmSetWindowAttribute(Handle, 35, ref edge, 4);
            customFrame = true;
            SetWindowPos(Handle, IntPtr.Zero, 0, 0, 0, 0, 0x0020 | 0x0002 | 0x0001 | 0x0004 | 0x0010);
        }
        catch { customFrame = false; }
    }

    protected override void WndProc(ref Message m)
    {
        const int WM_NCCALCSIZE = 0x0083;
        if (m.Msg == WM_NCCALCSIZE && m.WParam != IntPtr.Zero && customFrame)
        {
            var p = Marshal.PtrToStructure<NcCalcSizeParams>(m.LParam);
            int top = p.Rect0.Top;
            base.WndProc(ref m);
            p = Marshal.PtrToStructure<NcCalcSizeParams>(m.LParam);
            p.Rect0.Top = top + (WindowState == FormWindowState.Maximized ? FrameThickness() : 0);
            Marshal.StructureToPtr(p, m.LParam, false);
            m.Result = IntPtr.Zero;
            return;
        }
        base.WndProc(ref m);
    }

    int FrameThickness()
    {
        try { var dpi = GetDpiForWindow(Handle); return GetSystemMetricsForDpi(33, dpi) + GetSystemMetricsForDpi(92, dpi); }
        catch { return 8; }
    }

    void FitToScreen()
    {
        var scale = DeviceDpi / 96f;
        var area = Screen.FromHandle(Handle).WorkingArea;
        int W(float w) => Math.Min((int)(w * scale), (int)(area.Width * .94));
        int H(float h) => Math.Min((int)(h * scale), (int)(area.Height * .94));
        StartPosition = FormStartPosition.Manual;
        MinimumSize = new Size(W(980), H(620));
        Size = new Size(W(1280), H(820));
        Location = new Point(area.Left + (area.Width - Width) / 2, area.Top + (area.Height - Height) / 2);
    }

    public bool CustomFrame => customFrame;

    public void WindowCommand(string cmd)
    {
        switch (cmd)
        {
            case "min": WindowState = FormWindowState.Minimized; break;
            case "max": WindowState = WindowState == FormWindowState.Maximized ? FormWindowState.Normal : FormWindowState.Maximized; break;
            case "close": Close(); break;
        }
    }

    FormWindowState lastState = FormWindowState.Normal;
    protected override void OnResize(EventArgs e)
    {
        base.OnResize(e);
        if (WindowState == lastState) return;
        lastState = WindowState;
        Post($"{{\"type\":\"win\",\"max\":{(WindowState == FormWindowState.Maximized ? "true" : "false")}}}");
    }

    async Task InitAsync()
    {
        var profile = Path.Combine(Paths.Home, "launcher-webview");
        Directory.CreateDirectory(profile);
        var env = await CoreWebView2Environment.CreateAsync(null, profile);
        await view.EnsureCoreWebView2Async(env);
        var core = view.CoreWebView2;
        core.SetVirtualHostNameToFolderMapping("app.victory", Path.Combine(AppContext.BaseDirectory, "ui"), CoreWebView2HostResourceAccessKind.Allow);
        core.Settings.AreDefaultContextMenusEnabled = false;
        core.Settings.IsStatusBarEnabled = false;
        core.Settings.AreDevToolsEnabled = false;
        try { core.Settings.IsNonClientRegionSupportEnabled = true; } catch { }
        core.WebMessageReceived += (_, e) => bridge.OnMessage(e.WebMessageAsJson);
        core.NewWindowRequested += (_, e) => e.Handled = true;
        core.NavigationStarting += (_, e) => { if (!e.Uri.StartsWith("https://app.victory/", StringComparison.OrdinalIgnoreCase)) e.Cancel = true; };
        core.Navigate("https://app.victory/index.html");
    }

    public void Post(string json)
    {
        if (IsDisposed || !IsHandleCreated) return;
        void Send() { try { view.CoreWebView2?.PostWebMessageAsJson(json); } catch { } }
        if (InvokeRequired) BeginInvoke(Send); else Send();
    }

    public string? PickFile(string title, string filter)
    {
        string? picked = null;
        void Show()
        {
            using var dialog = new OpenFileDialog { Title = title, Filter = filter };
            if (dialog.ShowDialog(this) == DialogResult.OK) picked = dialog.FileName;
        }
        if (InvokeRequired) Invoke(Show); else Show();
        return picked;
    }

    public string? PickSaveFile(string title, string filter, string name)
    {
        string? picked = null;
        void Show()
        {
            using var dialog = new SaveFileDialog { Title = title, Filter = filter, FileName = name, OverwritePrompt = true };
            if (dialog.ShowDialog(this) == DialogResult.OK) picked = dialog.FileName;
        }
        if (InvokeRequired) Invoke(Show); else Show();
        return picked;
    }

    [StructLayout(LayoutKind.Sequential)] struct Rect { public int Left, Top, Right, Bottom; }
    [StructLayout(LayoutKind.Sequential)] struct NcCalcSizeParams { public Rect Rect0, Rect1, Rect2; public IntPtr Pos; }
    [DllImport("dwmapi.dll")] static extern int DwmSetWindowAttribute(IntPtr hwnd, int attribute, ref int value, int size);
    [DllImport("user32.dll")] static extern bool SetWindowPos(IntPtr hWnd, IntPtr after, int x, int y, int cx, int cy, uint flags);
    [DllImport("user32.dll")] static extern uint GetDpiForWindow(IntPtr hwnd);
    [DllImport("user32.dll")] static extern int GetSystemMetricsForDpi(int index, uint dpi);
}
