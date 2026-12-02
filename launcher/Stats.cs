// What the logs say about a run (the live one, the last one) and what this PC is.
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Microsoft.Win32;

namespace VictoryLauncher;

static partial class Stats
{
    // "INFO victory_gpu::host: 12.3 fps, 81.2 ms/frame (...), 8500 draws/frame, dropped 120 without a host pipeline (0 being made)"
    [GeneratedRegex(@"(\d\d):(\d\d):(\d\d)\.\d+Z\s+INFO victory_gpu::host: ([\d.]+) fps, ([\d.]+) ms/frame \(([\d.]+) preparing.*?(\d+) draws/frame, dropped (\d+) without a host pipeline \((\d+) being made\)")]
    private static partial Regex FrameLine();
    [GeneratedRegex(@"DLSS Frame Generation: (\d+) presents with it on, (\d+) off, (\d+) frames shown by it")]
    private static partial Regex FrameGenLine();
    [GeneratedRegex(@"the card about (\d+)% busy")]
    private static partial Regex CardLine();
    [GeneratedRegex(@"\x1B\[[0-9;?]*[A-Za-z]")]
    private static partial Regex Ansi();

    public static string? NewestLog()
    {
        try
        {
            var dir = new DirectoryInfo(Paths.Logs);
            if (!dir.Exists) return null;
            return dir.GetFiles("*.log").OrderByDescending(f => f.LastWriteTimeUtc).FirstOrDefault()?.FullName;
        }
        catch { return null; }
    }

    /// The last `bytes` of a file the game is still writing.
    static string Tail(string path, long bytes)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        var start = Math.Max(0, fs.Length - bytes);
        fs.Seek(start, SeekOrigin.Begin);
        using var r = new StreamReader(fs, Encoding.UTF8);
        return Ansi().Replace(r.ReadToEnd(), "");
    }

    static string Head(string path)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        using var r = new StreamReader(fs, Encoding.UTF8);
        return r.ReadLine() ?? "";
    }

    static double D(string s) => double.Parse(s, CultureInfo.InvariantCulture);

    /// The run in `path`: its settings line, its frame lines (fps over time) and a summary of the
    /// frames of the world (3,000 draws or more: not the title screen or a loading screen).
    public static JsonObject Session(string path, long tailBytes)
    {
        var o = new JsonObject { ["file"] = Path.GetFileName(path) };
        try
        {
            var head = Head(path);
            o["console"] = Regex.Match(head, @"console=(\S+)").Groups[1].Value;
            o["dlss"] = Regex.Match(head, @"VICTORY_DLSS_MODE=(\S+)").Groups[1].Value;
            var fg = Regex.Match(head, @"VICTORY_FRAMEGEN_X=(\d+)").Groups[1].Value;
            o["framegen"] = Regex.IsMatch(head, @"VICTORY_FRAMEGEN=1") ? fg : "0";
            o["res"] = head.Contains("VICTORY_NATIVE_1440P=1") ? "1440" : head.Contains("VICTORY_RENDER_1080P=1") ? "1080to1440" : "";

            var text = Tail(path, tailBytes);
            var points = new JsonArray();
            var world = new List<double>();
            var worldDraws = new List<double>();
            string? first = null, last = null;
            Match? lastFrame = null;
            foreach (Match m in FrameLine().Matches(text))
            {
                var t = $"{m.Groups[1].Value}:{m.Groups[2].Value}:{m.Groups[3].Value}";
                first ??= t; last = t;
                var fps = D(m.Groups[4].Value);
                var draws = D(m.Groups[7].Value);
                points.Add(new JsonArray(t, fps, draws));
                if (draws >= 3000) { world.Add(fps); worldDraws.Add(draws); }
                lastFrame = m;
            }
            // Keep the chart readable: the last 240 points (about 20 minutes).
            while (points.Count > 240) points.RemoveAt(0);
            o["points"] = points;
            if (lastFrame != null)
            {
                o["now"] = new JsonObject
                {
                    ["fps"] = D(lastFrame.Groups[4].Value),
                    ["ms"] = D(lastFrame.Groups[5].Value),
                    ["prep"] = D(lastFrame.Groups[6].Value),
                    ["draws"] = D(lastFrame.Groups[7].Value),
                    ["dropped"] = D(lastFrame.Groups[8].Value),
                    ["making"] = D(lastFrame.Groups[9].Value),
                };
            }
            if (world.Count > 0)
            {
                world.Sort(); worldDraws.Sort();
                o["median"] = world[world.Count / 2];
                o["low"] = world[world.Count / 10];
                o["high"] = world[world.Count * 9 / 10];
                o["draws"] = worldDraws[worldDraws.Count / 2];
                o["samples"] = world.Count;
            }
            var gen = FrameGenLine().Matches(text).LastOrDefault(m => m.Groups[1].Value != "0");
            if (gen != null && D(gen.Groups[1].Value) > 0)
                o["fgRatio"] = Math.Round(D(gen.Groups[3].Value) / D(gen.Groups[1].Value), 1);
            var card = CardLine().Matches(text).LastOrDefault();
            if (card != null) o["card"] = D(card.Groups[1].Value);
            o["from"] = first; o["to"] = last;
            o["when"] = File.GetLastWriteTime(path).ToString("MMM d, HH:mm", System.Globalization.CultureInfo.InvariantCulture);
        }
        catch (Exception e) { o["error"] = e.Message; }
        return o;
    }

    // victory-nvidia-play-20261129-020514-30076.log: the start's local time and the process id.
    [GeneratedRegex(@"-(\d{8}-\d{6})-(\d+)\.log$")]
    private static partial Regex LogName();
    [GeneratedRegex(@"^[\w.-]+\.log$")]
    private static partial Regex SafeLogName();

    /// A log of this launcher's folder by its file name, or null (never a path from elsewhere).
    public static string? LogPath(string name)
    {
        if (!SafeLogName().IsMatch(name)) return null;
        var path = Path.Combine(Paths.Logs, name);
        return File.Exists(path) ? path : null;
    }

    /// The last runs, newest first: when, how long, the settings, the frame rate in the world and
    /// how the run ended (as its log's last lines say).
    public static JsonArray Recent(int count, bool running)
    {
        var list = new JsonArray();
        FileInfo[] files;
        try { files = new DirectoryInfo(Paths.Logs).GetFiles("*.log").OrderByDescending(f => f.LastWriteTimeUtc).Take(count).ToArray(); }
        catch { return list; }
        for (var i = 0; i < files.Length; i++)
        {
            var f = files[i];
            var run = Session(f.FullName, 6L << 20);
            run.Remove("points");
            // The name's time is UTC, as the log's own lines are.
            var started = LogName().Match(f.Name) is { Success: true } n
                && DateTime.TryParseExact(n.Groups[1].Value, "yyyyMMdd-HHmmss", CultureInfo.InvariantCulture,
                    DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal, out var s)
                ? s : f.CreationTimeUtc;
            run["started"] = started.ToLocalTime().ToString("yyyy-MM-dd HH:mm");
            run["minutes"] = Math.Max(0, Math.Round((f.LastWriteTimeUtc - started).TotalMinutes, 1));
            run["bytes"] = f.Length;
            string end;
            try
            {
                var tail = Tail(f.FullName, 64 << 10);
                end = i == 0 && running ? "running"
                    : tail.Contains("panicked") ? "crashed"
                    : tail.Contains("warmed up; the game starts again") ? "warmup"
                    : tail.Contains("settings menu: restarting") ? "restarted"
                    : tail.Contains("ending the title") ? "closed"
                    : "stopped";
            }
            catch { end = "stopped"; }
            run["end"] = end;
            list.Add(run);
        }
        return list;
    }
}

/// This PC: the card, the processor, memory, Windows and the sound output (the game plays to
/// Windows' default output: a wrong default there was "no sound" once).
static class Pc
{
    public static JsonObject Describe()
    {
        var o = new JsonObject();
        try
        {
            using var cpu = Registry.LocalMachine.OpenSubKey(@"HARDWARE\DESCRIPTION\System\CentralProcessor\0");
            o["cpu"] = ((cpu?.GetValue("ProcessorNameString") as string) ?? "").Trim();
        }
        catch { }
        o["threads"] = Environment.ProcessorCount;
        var mem = new MemoryStatus { Length = (uint)Marshal.SizeOf<MemoryStatus>() };
        if (GlobalMemoryStatusEx(ref mem)) o["ramGb"] = Math.Round(mem.TotalPhys / 1073741824.0);
        try
        {
            using var cls = Registry.LocalMachine.OpenSubKey(@"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}");
            foreach (var name in cls?.GetSubKeyNames() ?? [])
            {
                if (!Regex.IsMatch(name, @"^\d{4}$")) continue;
                using var k = cls!.OpenSubKey(name);
                var desc = k?.GetValue("DriverDesc") as string;
                if (string.IsNullOrEmpty(desc)) continue;
                var bytes = k!.GetValue("HardwareInformation.qwMemorySize");
                long vram = bytes is long l ? l : bytes is byte[] b && b.Length >= 8 ? BitConverter.ToInt64(b) : 0;
                if (o["gpu"] == null || desc.Contains("NVIDIA", StringComparison.OrdinalIgnoreCase))
                {
                    o["gpu"] = desc;
                    o["vramGb"] = Math.Round(vram / 1073741824.0);
                    o["driver"] = k.GetValue("DriverVersion") as string;
                }
            }
        }
        catch { }
        o["windows"] = Environment.OSVersion.Version.ToString();
        o["audio"] = Audio.DefaultOutput();
        return o;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct MemoryStatus
    {
        public uint Length, MemoryLoad;
        public ulong TotalPhys, AvailPhys, TotalPageFile, AvailPageFile, TotalVirtual, AvailVirtual, AvailExtendedVirtual;
    }
    [DllImport("kernel32.dll")] static extern bool GlobalMemoryStatusEx(ref MemoryStatus status);
}

/// Windows' default sound output, by name.
static class Audio
{
    [ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")] class MMDeviceEnumerator { }
    [Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMMDeviceEnumerator { int NotUsed(); [PreserveSig] int GetDefaultAudioEndpoint(int flow, int role, out IMMDevice device); }
    [Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMMDevice { int Activate(); [PreserveSig] int OpenPropertyStore(int access, out IPropertyStore store); }
    [Guid("886d8eeb-8cf2-4446-8d02-cdba1dbdcf99"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IPropertyStore { int GetCount(); int GetAt(); [PreserveSig] int GetValue(ref PropertyKey key, out PropVariant value); }
    [StructLayout(LayoutKind.Sequential)] struct PropertyKey { public Guid Fmtid; public int Pid; }
    [StructLayout(LayoutKind.Explicit)] struct PropVariant { [FieldOffset(0)] public ushort Vt; [FieldOffset(8)] public IntPtr Pointer; }

    public static string? DefaultOutput()
    {
        try
        {
            var e = (IMMDeviceEnumerator)new MMDeviceEnumerator();
            if (e.GetDefaultAudioEndpoint(0, 1, out var dev) != 0) return null;
            if (dev.OpenPropertyStore(0, out var store) != 0) return null;
            var key = new PropertyKey { Fmtid = new Guid("a45c254e-df1c-4efd-8020-67d146a850e0"), Pid = 14 };   // PKEY_Device_FriendlyName
            if (store.GetValue(ref key, out var v) != 0 || v.Vt != 31) return null;   // VT_LPWSTR
            return Marshal.PtrToStringUni(v.Pointer);
        }
        catch { return null; }
    }
}
