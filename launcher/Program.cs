// VIctory NVIDIA launcher: start-up, one window at a time.
using System.Diagnostics;

namespace VictoryLauncher;

static class Program
{
    [STAThread]
    static void Main(string[] args)
    {
        // Started by an update: the launcher that installed it closes first.
        if (args.Length == 2 && args[0] == "--after-update" && int.TryParse(args[1], out var pid))
        {
            try { using var old = Process.GetProcessById(pid); old.WaitForExit(30_000); } catch { }
        }
        using var single = new Mutex(true, @"Local\VIctoryNvidiaLauncher", out bool first);
        if (!first)
        {
            MessageBox.Show("The launcher is already open.", "VIctory NVIDIA", MessageBoxButtons.OK, MessageBoxIcon.Information);
            return;
        }
        Updater.CleanUp();
        ApplicationConfiguration.Initialize();
        Application.Run(new MainForm());
    }
}
