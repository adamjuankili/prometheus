// Where things are, the F1 menu's settings file (shared with the game: the launcher writes the
// same file F1 does, so both always show the same choices) and the launcher's own preferences.
using System.Text.Json;
using System.Text.Json.Nodes;

namespace VictoryLauncher;

static class Paths
{
    /// `%LOCALAPPDATA%\victory`, or the folder VICTORY_HOME names: where `victory play` keeps
    /// the settings file, the logs, the caches and the saves.
    public static string Home
    {
        get
        {
            var set = Environment.GetEnvironmentVariable("VICTORY_HOME");
            if (!string.IsNullOrWhiteSpace(set)) return set;
            return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "victory");
        }
    }

    public static string SettingsFile => Path.Combine(Home, "victory-settings.txt");
    public static string Logs => Path.Combine(Home, "logs");
    public static string Prefs => Path.Combine(Home, "launcher.json");
    public static string Bindings => Path.Combine(Home, "bindings.ini");
    public static string SaveData => Path.Combine(Home, "data", "7952987A");

    /// The repository: the first folder up from the launcher with `Cargo.toml` and `apps\victory`.
    public static string? Repo
    {
        get
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir != null)
            {
                if (File.Exists(Path.Combine(dir.FullName, "Cargo.toml")) && Directory.Exists(Path.Combine(dir.FullName, "apps", "victory")))
                    return dir.FullName;
                dir = dir.Parent;
            }
            return null;
        }
    }

    /// The emulator: the repository's build (target/release or target/diag), else, for the normal
    /// build, a victory.exe from a release put beside the launcher or beside the game.
    public static string? VictoryExe(string build)
    {
        var candidates = new List<string>();
        if (Repo is { } repo) candidates.Add(Path.Combine(repo, "target", build == "diag" ? "diag" : "release", "victory.exe"));
        if (build != "diag")
        {
            candidates.Add(Path.Combine(AppContext.BaseDirectory, "victory.exe"));
            var game = VictoryLauncher.Prefs.Load().GameExe;
            if (!string.IsNullOrEmpty(game) && Path.GetDirectoryName(game) is { } dir) candidates.Add(Path.Combine(dir, "victory.exe"));
        }
        return candidates.FirstOrDefault(File.Exists);
    }

    /// NVIDIA's Streamline files: the repository's nvidia-sdk (Get-NVIDIA-DLSS.cmd), else where
    /// `victory get-dlss` puts them.
    public static string? StreamlineDir
    {
        get
        {
            var candidates = new List<string>();
            if (Repo is { } repo) candidates.Add(Path.Combine(repo, "nvidia-sdk", "Streamline", "bin", "x64"));
            candidates.Add(Path.Combine(Home, "nvidia-sdk", "Streamline", "bin", "x64"));
            return candidates.FirstOrDefault(d => File.Exists(Path.Combine(d, "sl.interposer.dll")));
        }
    }
}

/// The F1 menu's file: `NAME=value` lines (an empty value: unset), its first line a comment.
/// Lines the launcher does not know are kept as they are.
sealed class SettingsFile
{
    const string Header = "# Saved by the F1 menu; applied over the play settings at every start (an empty value: unset).";
    readonly List<(string Key, string Value)> lines = new();

    public static SettingsFile Load()
    {
        var file = new SettingsFile();
        // First start of the launcher: what the F1 menu saved under play-foxhound.ps1 (the
        // repository's own file) is taken over once.
        if (!File.Exists(Paths.SettingsFile) && Paths.Repo is { } repo)
        {
            var old = Path.Combine(repo, "victory-settings.txt");
            if (File.Exists(old))
            {
                Directory.CreateDirectory(Paths.Home);
                try { File.Copy(old, Paths.SettingsFile); } catch { }
            }
        }
        if (File.Exists(Paths.SettingsFile))
        {
            foreach (var raw in File.ReadAllLines(Paths.SettingsFile))
            {
                var at = raw.IndexOf('=');
                if (at <= 0) continue;
                var key = raw[..at].Trim();
                if (!key.StartsWith("VICTORY_")) continue;
                file.lines.Add((key, raw[(at + 1)..].Trim()));
            }
        }
        return file;
    }

    /// The value saved for `key`: the last line of it, or null when none.
    public string? Get(string key)
    {
        for (int i = lines.Count - 1; i >= 0; i--) if (lines[i].Key == key) return lines[i].Value;
        return null;
    }

    public void Set(string key, string value)
    {
        lines.RemoveAll(l => l.Key == key);
        lines.Add((key, value));
    }

    public void Remove(IEnumerable<string> keys)
    {
        var set = keys.ToHashSet();
        lines.RemoveAll(l => set.Contains(l.Key));
    }

    public void Save()
    {
        Directory.CreateDirectory(Paths.Home);
        var text = Header + "\r\n" + string.Concat(lines.Select(l => $"{l.Key}={l.Value}\r\n"));
        var temp = Paths.SettingsFile + ".tmp";
        File.WriteAllText(temp, text);
        File.Move(temp, Paths.SettingsFile, true);
    }

    public JsonObject ToJson()
    {
        var o = new JsonObject();
        foreach (var (k, v) in lines) o[k] = v;
        return o;
    }
}

/// What the page may set: the keys and values of ui\settings.json (the same choices as F1's).
sealed class Catalog
{
    readonly Dictionary<string, HashSet<string>> values = new();

    public static Catalog Load()
    {
        var catalog = new Catalog();
        try
        {
            var root = JsonNode.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "ui", "settings.json")))!;
            foreach (var section in root["sections"]!.AsArray())
                foreach (var item in section!["items"]!.AsArray())
                {
                    var key = (string)item!["key"]!;
                    catalog.values[key] = item["values"]!.AsArray().Select(v => (string)v![0]!).ToHashSet();
                }
        }
        catch { }
        return catalog;
    }

    public bool Allows(string key, string value) => values.TryGetValue(key, out var v) && v.Contains(value);
    public IEnumerable<string> Keys => values.Keys;
}

/// The launcher's own choices, apart from the game's: the title's executable, the build and
/// switches added by hand.
sealed class Prefs
{
    public string GameExe { get; set; } = "";
    public string Build { get; set; } = "release";
    public List<string> Extra { get; set; } = new();
    public bool CloseOnPlay { get; set; }
    /// Updates are fetched and installed by themselves (never while the game runs).
    public bool AutoUpdate { get; set; } = true;
    /// The VIctory-NVIDIA release the victory.exe beside the launcher came from (an update writes
    /// it; a release zip names its own in version.json).
    public string VictoryTag { get; set; } = "";

    /// The VIctory-NVIDIA release the zip's victory.exe was built on, from version.json.
    public static string BundledVictoryTag()
    {
        try
        {
            var file = Path.Combine(AppContext.BaseDirectory, "version.json");
            if (File.Exists(file)) return (string?)JsonNode.Parse(File.ReadAllText(file))?["victory"] ?? "";
        }
        catch { }
        return "";
    }

    static readonly JsonSerializerOptions Options = new() { WriteIndented = true };

    public static Prefs Load()
    {
        try
        {
            if (File.Exists(Paths.Prefs))
                return JsonSerializer.Deserialize<Prefs>(File.ReadAllText(Paths.Prefs)) ?? new Prefs();
        }
        catch { }
        var p = new Prefs();
        // The dump named in the repository's victory.toml (game_dir), if there is one.
        if (Paths.Repo is { } repo && File.Exists(Path.Combine(repo, "victory.toml")))
        {
            foreach (var line in File.ReadAllLines(Path.Combine(repo, "victory.toml")))
            {
                var t = line.Trim();
                if (!t.StartsWith("game_dir")) continue;
                var at = t.IndexOf('=');
                if (at < 0) continue;
                var dir = t[(at + 1)..].Trim().Trim('\'', '"');
                var exe = Path.Combine(dir, "game_scarlett_master.exe");
                if (File.Exists(exe)) p.GameExe = exe;
            }
        }
        return p;
    }

    public void Save()
    {
        Directory.CreateDirectory(Paths.Home);
        File.WriteAllText(Paths.Prefs, JsonSerializer.Serialize(this, Options));
    }

    public JsonObject ToJson() => new()
    {
        ["gameExe"] = GameExe,
        ["gameFound"] = File.Exists(GameExe),
        ["build"] = Build,
        ["extra"] = string.Join("\n", Extra),
        ["closeOnPlay"] = CloseOnPlay,
        ["autoUpdate"] = AutoUpdate,
    };
}
