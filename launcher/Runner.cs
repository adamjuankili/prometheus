// Starts the game with `victory play` (the fork's own launcher, built into victory.exe) and passes
// what it prints to the page. The game itself logs to %LOCALAPPDATA%\victory\logs.
using System.Diagnostics;
using System.Text;

namespace VictoryLauncher;

sealed class Runner : IDisposable
{
    readonly Action<string, string?> output;
    readonly Action<int> ended;
    Process? process;

    public Runner(Action<string, string?> output, Action<int> ended)
    {
        this.output = output;
        this.ended = ended;
    }

    /// Any victory.exe running, ours or not (F1's "save and restart" starts a new one itself).
    public static bool GameRunning()
    {
        try
        {
            foreach (var p in Process.GetProcessesByName("victory"))
            {
                using (p)
                {
                    // `victory play` itself only waits on the game; the game is the one with a window.
                    if (p.MainWindowHandle != IntPtr.Zero) return true;
                }
            }
        }
        catch { }
        return false;
    }

    public static bool AnyVictory()
    {
        try { var all = Process.GetProcessesByName("victory"); foreach (var p in all) p.Dispose(); return all.Length > 0; }
        catch { return false; }
    }

    public bool Busy => process is { HasExited: false };

    /// `victory play <exe> [--preload] [--set NAME=VALUE ...]`, from the repository's folder (its
    /// victory.toml) with NVIDIA's files named.
    public string? Start(Prefs prefs, bool preload, IEnumerable<string>? oneOff = null)
    {
        if (Busy || AnyVictory()) return "The game is already running.";
        var victory = Paths.VictoryExe(prefs.Build);
        if (victory == null) return prefs.Build == "diag"
            ? "There is no diagnostics build (target\\diag\\victory.exe). Build it first or switch back to the normal build."
            : "victory.exe not found: put it beside the launcher or beside game_scarlett_master.exe (or build VIctory-NVIDIA).";
        if (!File.Exists(prefs.GameExe)) return "Pick your game_scarlett_master.exe in Settings › Launcher.";

        var args = new StringBuilder("play ").Append(Quote(prefs.GameExe));
        if (preload) args.Append(" --preload");
        foreach (var set in prefs.Extra.Concat(oneOff ?? []))
        {
            var s = set.Trim();
            if (s.Length == 0 || !s.StartsWith("VICTORY_") || !s.Contains('=')) continue;
            args.Append(" --set ").Append(Quote(s));
        }
        var info = new ProcessStartInfo(victory, args.ToString())
        {
            WorkingDirectory = Paths.Repo ?? Path.GetDirectoryName(victory)!,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            RedirectStandardInput = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };
        // Switches left in this process's environment would reach the game: only paths stay.
        foreach (var key in info.Environment.Keys.Where(k => k.StartsWith("VICTORY_") && k is not ("VICTORY_HOME" or "VICTORY_CONFIG")).ToList())
            info.Environment.Remove(key);
        if (Paths.StreamlineDir is { } sl) info.Environment["VICTORY_STREAMLINE_DIR"] = sl;

        output($"> victory {args}\n", "cmd");
        try
        {
            process = new Process { StartInfo = info, EnableRaisingEvents = true };
            process.OutputDataReceived += (_, e) => { if (e.Data != null) output(e.Data + "\n", null); };
            process.ErrorDataReceived += (_, e) => { if (e.Data != null) output(e.Data + "\n", "warn"); };
            process.Exited += (_, _) =>
            {
                int code = 0;
                try { code = process!.ExitCode; } catch { }
                ended(code);
            };
            process.Start();
            // Questions `victory play` asks on a console (fetch NVIDIA's files?) get no answer here:
            // the launcher has its own buttons for them.
            process.StandardInput.Close();
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
        }
        catch (Exception e)
        {
            process = null;
            return "Could not start: " + e.Message;
        }
        return null;
    }

    /// Runs another `victory` command (get-dlss, get-fsr) with its output on the page.
    public string? RunTool(string build, string command)
    {
        if (Busy) return "Wait for the current command to finish.";
        var victory = Paths.VictoryExe(build) ?? Paths.VictoryExe("release");
        if (victory == null) return "victory.exe not found.";
        var info = new ProcessStartInfo(victory, command)
        {
            WorkingDirectory = Paths.Repo ?? Path.GetDirectoryName(victory)!,
            UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardOutput = true, RedirectStandardError = true, RedirectStandardInput = true,
        };
        output($"> victory {command}\n", "cmd");
        process = new Process { StartInfo = info, EnableRaisingEvents = true };
        process.OutputDataReceived += (_, e) => { if (e.Data != null) output(e.Data + "\n", null); };
        process.ErrorDataReceived += (_, e) => { if (e.Data != null) output(e.Data + "\n", "warn"); };
        process.Exited += (_, _) => { int c = 0; try { c = process!.ExitCode; } catch { } ended(c); };
        process.Start();
        process.StandardInput.Close();
        process.BeginOutputReadLine();
        process.BeginErrorReadLine();
        return null;
    }

    /// Asks the game's window to close, as its own X would (the game saves its settings, then ends).
    public static bool CloseGame(bool force)
    {
        bool any = false;
        foreach (var p in Process.GetProcessesByName("victory"))
        {
            using (p)
            {
                any = true;
                try
                {
                    if (force) p.Kill(true);
                    else if (p.MainWindowHandle != IntPtr.Zero) p.CloseMainWindow();
                }
                catch { }
            }
        }
        return any;
    }

    static string Quote(string s) => "\"" + s.Replace("\"", "\\\"") + "\"";

    public void Dispose()
    {
        try { process?.Dispose(); } catch { }
    }
}
