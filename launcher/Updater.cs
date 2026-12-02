// Updates from GitHub releases, checked at start and every few hours:
//  - victory.exe from this fork's `launcher-v<version>` releases (their `victory.exe`: built from this
//    fork, on trustno1-coder/VIctory-NVIDIA, with the F1 menu, the stats panel and full screen of this fork);
//  - the launcher itself from asdaasdsaddf/VIctory-NVIDIA (a `launcher-v<version>` release's zip).
// Every download is checked against the SHA-256 GitHub (or the release notes) gives for it before it
// is used, and nothing is replaced while the game runs. A launcher or victory.exe that runs from the
// source repository (target\release) is never replaced: that one is updated by building it.
using System.Diagnostics;
using System.IO.Compression;
using System.Net.Http.Headers;
using System.Reflection;
using System.Security.Cryptography;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace VictoryLauncher;

sealed record Asset(string Name, string Url, long Size, string? Sha256);
sealed record Release(string Tag, string Page, Asset? Asset);

static partial class Updater
{
    public const string LauncherRepo = "asdaasdsaddf/VIctory-NVIDIA";
    /// Where victory.exe comes from: this fork's builds, attached to its launcher releases.
    public const string VictoryRepo = LauncherRepo;

    static readonly HttpClient Http = MakeClient();

    static HttpClient MakeClient()
    {
        var h = new HttpClient { Timeout = TimeSpan.FromMinutes(10) };
        h.DefaultRequestHeaders.UserAgent.Add(new ProductInfoHeaderValue("VIctoryLauncher", Current.ToString(3)));
        h.DefaultRequestHeaders.Accept.Add(new MediaTypeWithQualityHeaderValue("application/vnd.github+json"));
        return h;
    }

    /// This launcher's version (the csproj's <Version>).
    public static Version Current => Assembly.GetExecutingAssembly().GetName().Version ?? new Version(1, 0, 0);

    /// The launcher runs from a release folder (not from the source repository): it may replace itself.
    public static bool LauncherUpdatable => Paths.Repo == null;

    /// The victory.exe the launcher would start, when it is a release's (beside the launcher or the game).
    public static string? UpdatableVictory()
    {
        var exe = Paths.VictoryExe("release");
        if (exe == null) return null;
        if (Paths.Repo is { } repo && exe.StartsWith(Path.Combine(repo, "target"), StringComparison.OrdinalIgnoreCase)) return null;
        return exe;
    }

    [GeneratedRegex(@"SHA-256 of victory\.exe:\s*`?([0-9a-fA-F]{64})")]
    private static partial Regex ShaInNotes();

    /// The newest release of `repo` whose tag passes `tag`, with the first asset `pick` accepts.
    public static async Task<Release?> Latest(string repo, Func<string, bool> tag, Func<string, bool> pick)
    {
        var json = await Http.GetStringAsync($"https://api.github.com/repos/{repo}/releases?per_page=20");
        foreach (var r in JsonNode.Parse(json)!.AsArray())
        {
            if (r is null || (bool?)r["draft"] == true || (bool?)r["prerelease"] == true) continue;
            var name = (string?)r["tag_name"] ?? "";
            if (!tag(name)) continue;
            Asset? asset = null;
            foreach (var a in r["assets"]?.AsArray() ?? [])
            {
                var file = (string?)a?["name"] ?? "";
                if (!pick(file)) continue;
                var sha = ((string?)a!["digest"])?.Replace("sha256:", "");
                if (sha is null && ShaInNotes().Match((string?)r["body"] ?? "") is { Success: true } m) sha = m.Groups[1].Value;
                asset = new Asset(file, (string?)a["browser_download_url"] ?? "", (long?)a["size"] ?? 0, sha?.ToLowerInvariant());
                break;
            }
            return new Release(name, (string?)r["html_url"] ?? "", asset);
        }
        return null;
    }

    public static Task<Release?> LatestVictory() =>
        Latest(VictoryRepo, t => t.StartsWith("launcher-v"), f => f.Equals("victory.exe", StringComparison.OrdinalIgnoreCase));

    /// Whether the victory.exe of release `latest` is newer than the one from `current` (a release tag;
    /// one of trustno1-coder's `v...` tags, or none, is older than any of this fork's builds).
    public static bool VictoryNewer(string latest, string current)
    {
        static Version? Of(string tag) =>
            tag.StartsWith("launcher-v") && Version.TryParse(tag["launcher-v".Length..], out var v) ? v : null;
        var l = Of(latest);
        if (l == null) return false;
        return Of(current) is not { } c || l > c;
    }

    public static Task<Release?> LatestLauncher() =>
        Latest(LauncherRepo, t => t.StartsWith("launcher-v"), f => f.StartsWith("VIctoryLauncher", StringComparison.OrdinalIgnoreCase) && f.EndsWith(".zip"));

    public static Version? LauncherVersion(Release r) =>
        Version.TryParse(r.Tag["launcher-v".Length..], out var v) ? v : null;

    public static string Sha256Of(string file)
    {
        using var s = File.OpenRead(file);
        return Convert.ToHexString(SHA256.HashData(s)).ToLowerInvariant();
    }

    /// Downloads `asset` into the updates folder and checks it; the path of the checked file.
    static async Task<string> Download(Asset asset, Action<string> say)
    {
        if (string.IsNullOrEmpty(asset.Sha256)) throw new InvalidOperationException($"{asset.Name}: the release gives no SHA-256, so it is not used.");
        var dir = Path.Combine(Paths.Home, "updates");
        Directory.CreateDirectory(dir);
        var file = Path.Combine(dir, asset.Name);
        var part = file + ".part";
        say($"Downloading {asset.Name} ({asset.Size / (1024.0 * 1024.0):0.0} MB)…");
        using (var response = await Http.GetAsync(asset.Url, HttpCompletionOption.ResponseHeadersRead))
        {
            response.EnsureSuccessStatusCode();
            await using var from = await response.Content.ReadAsStreamAsync();
            await using var to = File.Create(part);
            await from.CopyToAsync(to);
        }
        var got = Sha256Of(part);
        if (got != asset.Sha256)
        {
            File.Delete(part);
            throw new InvalidOperationException($"{asset.Name}: the download does not match its SHA-256; it was thrown away.");
        }
        File.Move(part, file, true);
        return file;
    }

    /// Puts a newer victory.exe in place of `target` (the old one is kept as victory.exe.old).
    public static async Task InstallVictory(Release release, string target, Action<string> say)
    {
        var file = await Download(release.Asset!, say);
        if (Runner.AnyVictory()) throw new InvalidOperationException("The game started meanwhile; the update waits for it to close.");
        var old = target + ".old";
        if (File.Exists(old)) File.Delete(old);
        if (File.Exists(target)) File.Move(target, old);
        File.Move(file, target);
    }

    /// Unpacks a newer launcher over this one and starts it; this one then closes. The running exe
    /// can't be overwritten but can be renamed, so it moves aside (deleted at the next start).
    public static async Task InstallLauncher(Release release, Action<string> say)
    {
        var zip = await Download(release.Asset!, say);
        var app = AppContext.BaseDirectory;
        var unpacked = Path.Combine(Paths.Home, "updates", "launcher-" + release.Tag);
        if (Directory.Exists(unpacked)) Directory.Delete(unpacked, true);
        ZipFile.ExtractToDirectory(zip, unpacked);
        // The zip may hold everything in one folder.
        var root = File.Exists(Path.Combine(unpacked, "VIctoryLauncher.exe")) ? unpacked
            : Directory.GetDirectories(unpacked).FirstOrDefault(d => File.Exists(Path.Combine(d, "VIctoryLauncher.exe")))
              ?? throw new InvalidOperationException("The launcher zip has no VIctoryLauncher.exe.");
        say("Installing the new launcher…");
        foreach (var from in Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories))
        {
            var rel = Path.GetRelativePath(root, from);
            var to = Path.Combine(app, rel);
            // victory.exe has its own updates: a copy already here is not swapped for the zip's.
            if (rel.Equals("victory.exe", StringComparison.OrdinalIgnoreCase) && File.Exists(to)) continue;
            Directory.CreateDirectory(Path.GetDirectoryName(to)!);
            if (File.Exists(to))
            {
                var aside = to + ".old";
                if (File.Exists(aside)) File.Delete(aside);
                File.Move(to, aside);
            }
            File.Copy(from, to);
        }
        Process.Start(new ProcessStartInfo(Path.Combine(app, "VIctoryLauncher.exe"), $"--after-update {Environment.ProcessId}")
        { UseShellExecute = false, WorkingDirectory = app });
    }

    /// What earlier updates moved aside.
    public static void CleanUp()
    {
        try
        {
            foreach (var f in Directory.EnumerateFiles(AppContext.BaseDirectory, "*.old", SearchOption.AllDirectories))
                try { File.Delete(f); } catch { }
        }
        catch { }
    }
}
