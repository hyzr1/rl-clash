using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Security.Cryptography;

internal static class Hyper
{
    [DllImport("kernel32.dll")] private static extern IntPtr GetStdHandle(int id);
    [DllImport("kernel32.dll")] private static extern bool GetConsoleMode(IntPtr handle, out uint mode);
    [DllImport("kernel32.dll")] private static extern bool SetConsoleMode(IntPtr handle, uint mode);

    private static readonly string Folder = AppDomain.CurrentDomain.BaseDirectory;
    private static readonly string[] Models = { "mk-night", "drill3", "aq-trio", "bait-rl-16960", "miner-wb" };
    private static int selected = Array.IndexOf(Models, "aq-trio");
    private static bool color;
    private static int? device;
    private static bool watch, diagnostics;
    private static bool fast = true;
    private static int repeat, challenge;
    private static int target = 1, gems = 100;
    private static string webhook;
    private static readonly string[] Repeats = { "off", "games", "wins", "nonstop" };
    private static readonly string[] Challenges = { "stop", "unlimited", "limit" };

    private static string GlobalSettings { get { return Path.Combine(Folder, "hyper-classic.settings"); } }
    private static string SettingsPath
    {
        get { return device.HasValue ? Path.Combine(Folder, "mumu-" + device + ".settings") : GlobalSettings; }
    }
    private static string DeviceName
    {
        get { return device.HasValue ? "MuMu ID " + device : "Default (port 16384)"; }
    }

    private static void UseDevice(int? id)
    {
        device = id;
        if (File.Exists(SettingsPath)) LoadSettings();
        else
        {
            watch = diagnostics = false;
            challenge = repeat = 0;
            gems = 100;
            target = 1;
            webhook = null;
            fast = true;
        }
        device = id;
        if (!Console.IsOutputRedirected) Console.Title = "Hyper Classic - " + DeviceName;
    }

    private static int ReadInt(string[] values, int index, int fallback, int min, int max)
    {
        int value;
        return Int32.TryParse(values[index], out value) && value >= min && value <= max ? value : fallback;
    }

    private static void LoadSettings()
    {
        try
        {
            if (!File.Exists(SettingsPath)) return;
            var values = File.ReadAllLines(SettingsPath);
            if (values.Length != 10) return;
            int model = Array.IndexOf(Models, values[0]);
            if (model >= 0) selected = model;
            int id = ReadInt(values, 1, -1, 0, Int32.MaxValue);
            device = id >= 0 ? (int?)id : null;
            watch = values[2] == "True";
            fast = values[3] != "False";
            repeat = ReadInt(values, 4, 0, 0, Repeats.Length - 1);
            target = ReadInt(values, 5, 1, 1, Int32.MaxValue);
            challenge = ReadInt(values, 6, 0, 0, Challenges.Length - 1);
            gems = ReadInt(values, 7, 100, 1, Int32.MaxValue);
            diagnostics = values[8] == "True";
            if (values[9].Length > 0)
                webhook = Encoding.UTF8.GetString(ProtectedData.Unprotect(
                    Convert.FromBase64String(values[9]), null, DataProtectionScope.CurrentUser));
        }
        catch (Exception error) { Console.Error.WriteLine("Could not read Hyper Classic settings: " + error.Message); }
    }

    private static void SaveSettings()
    {
        string temporary = SettingsPath + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            string secret = String.IsNullOrEmpty(webhook) ? "" : Convert.ToBase64String(
                ProtectedData.Protect(Encoding.UTF8.GetBytes(webhook), null, DataProtectionScope.CurrentUser));
            File.WriteAllLines(temporary, new[] { Models[selected], device.HasValue ? device.Value.ToString() : "",
                watch.ToString(), fast.ToString(), repeat.ToString(), target.ToString(),
                challenge.ToString(), gems.ToString(), diagnostics.ToString(), secret });
            if (File.Exists(SettingsPath)) File.Replace(temporary, SettingsPath, null);
            else File.Move(temporary, SettingsPath);
        }
        catch (Exception error) { Console.Error.WriteLine("Could not save Hyper Classic settings: " + error.Message); }
        finally { if (File.Exists(temporary)) File.Delete(temporary); }
    }

    private static ProcessStartInfo Backend(string args)
    {
        var cache = Path.Combine(Folder, "..", "appdata", "local-model");
        var python = Path.Combine(cache, "runtime-hyper", "Scripts", "python.exe");
        var info = new ProcessStartInfo(python, "-I -B -u \"" + Path.Combine(Folder, "live.py") + "\" " + args)
        {
            WorkingDirectory = Folder,
            UseShellExecute = false,
        };
        info.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
        return info;
    }

    private static int Positive(string label, int current)
    {
        Console.Write("  " + label + " > ");
        int value;
        return Int32.TryParse(Console.ReadLine(), out value) && value > 0 ? value : current;
    }

    private static void SelectDevice()
    {
        Console.WriteLine("  Device ID   Name   Running (1 = yes)");
        using (var listing = Process.Start(Backend("--list-devices"))) listing.WaitForExit();
        Console.Write("  Device ID or A for automatic > ");
        var input = Console.ReadLine();
        int id;
        if (String.Equals(input, "a", StringComparison.OrdinalIgnoreCase)) UseDevice(null);
        else if (Int32.TryParse(input, out id) && id >= 0) UseDevice(id);
    }

    private static void Setting(string key, string label, string value)
    {
        Console.WriteLine("  " + Paint(key, 101, 193, 255) + "  " + label.PadRight(22) + value);
    }

    private static int Cycle(int value, int[] presets, bool back)
    {
        int next = back ? presets.LastOrDefault(n => n < value) : presets.FirstOrDefault(n => n > value);
        return next > 0 ? next : presets[back ? presets.Length - 1 : 0];
    }

    private static string Paint(string text, int r, int g, int b)
    {
        return color ? String.Format("\x1b[38;2;{0};{1};{2}m{3}\x1b[0m", r, g, b, text) : text;
    }

    private static void Banner()
    {
        if (!Console.IsOutputRedirected) Console.Clear();
        string[] logo = {
            "██╗  ██╗ ██╗   ██╗ ██████╗  ███████╗ ██████╗",
            "██║  ██║ ╚██╗ ██╔╝ ██╔══██╗ ██╔════╝ ██╔══██╗",
            "███████║  ╚████╔╝  ██████╔╝ █████╗   ██████╔╝",
            "██╔══██║   ╚██╔╝   ██╔═══╝  ██╔══╝   ██╔══██╗",
            "██║  ██║    ██║    ██║      ███████╗ ██║  ██║",
            "╚═╝  ╚═╝    ╚═╝    ╚═╝      ╚══════╝ ╚═╝  ╚═╝"
        };
        for (int y = 0; y < logo.Length; y++)
            Console.WriteLine("  " + Paint(logo[y], 55 + y * 17, 115 + y * 20, 255));
        Console.WriteLine();
        Setting("1", "MK Bait", "Champion" + (selected == 0 ? "  ◀" : ""));
        Setting("2", "AQ Drill", "Champion" + (selected == 1 ? "  ◀" : ""));
        Setting("3", "AQ Piggies FB", "Trio Champion" + (selected == 2 ? "  ◀" : ""));
        Setting("4", "Log Bait", "League 16,960" + (selected == 3 ? "  ◀" : ""));
        Setting("5", "Miner Wall Breakers", "Champion" + (selected == 4 ? "  ◀" : ""));
        Console.WriteLine();
        Setting("D", "MuMu device", DeviceName);
        Setting("P", "Mode", watch ? "Watch" : "Play");
        Setting("F", "Reaction", fast ? "Fast" : "Standard");
        Setting("R", "Repeat", Repeats[repeat] + (watch ? " (paused in Watch)" : ""));
        if (repeat == 1 || repeat == 2) Setting("T", "Match target", target.ToString());
        Setting("C", "Challenge", Models[selected] == "miner-wb" ? "stop (Miner)" : Challenges[challenge]);
        Setting("G", "Gem limit", gems.ToString());
        Setting("W", "Discord alerts", String.IsNullOrEmpty(webhook) ? "Off" : "On");
        Setting("X", "Diagnostics", diagnostics ? "On" : "Off");
        Console.WriteLine();
        Console.WriteLine("  Enter start · 1–5 start model · M select next · Q quit");
        Console.WriteLine("  Shift reverses R/T/C/G · Alt+T or Alt+G enters a custom value");
    }

    private static void Run(string model)
    {
        string args = "--full-checkpoint " + model + " --reaction " + (fast ? "fast" : "standard")
            + " --repeat " + (watch ? "off" : Repeats[repeat]) + ((repeat == 1 || repeat == 2) ? " --target " + target : "")
            + " --challenge " + (model == "miner-wb" ? "stop" : Challenges[challenge]) + " --gems " + gems
            + (diagnostics ? " --diagnostics" : "")
            + (device.HasValue ? " --device " + device.Value : "") + (watch ? " --watch" : "");
        var info = Backend(args);
        info.RedirectStandardInput = true;
        info.EnvironmentVariables.Remove("ARENA_LAB_DISCORD_WEBHOOK");
        if (!String.IsNullOrEmpty(webhook)) info.EnvironmentVariables["ARENA_LAB_DISCORD_WEBHOOK"] = webhook;
        using (var worker = Process.Start(info))
        {
            Console.WriteLine(Paint("  " + DeviceName + " · Q stops · R stops repeat", 101, 193, 255));
            bool closing = false;
            while (!worker.WaitForExit(100))
            {
                if (Console.IsInputRedirected || !Console.KeyAvailable) continue;
                var key = Console.ReadKey(true).Key;
                if (key == ConsoleKey.Q && !closing)
                {
                    worker.StandardInput.Close();
                    closing = true;
                }
                else if (key == ConsoleKey.R && !closing)
                {
                    worker.StandardInput.WriteLine("stop-repeat");
                    worker.StandardInput.Flush();
                }
            }
            if (worker.ExitCode != 0) Console.WriteLine("  Session exited with code " + worker.ExitCode + ".");
        }
    }

    private static void Main(string[] args)
    {
        LoadSettings();
        Console.OutputEncoding = Encoding.UTF8;
        if (args.Length == 1 && args[0] == "--mk-night")
        {
            device = 0; fast = true; repeat = 3; watch = false; challenge = 0;
            webhook = ""; diagnostics = false;
            Console.Title = "Hyper MK Bait Auto - MuMu 0";
            Run("mk-night");
            return;
        }
        int id;
        if (args.Length == 2 && args[0] == "--device" && Int32.TryParse(args[1], out id) && id >= 0)
            UseDevice(id);
        if (!Console.IsOutputRedirected) Console.Title = "Hyper Classic - " + DeviceName;
        uint mode;
        IntPtr stdout = GetStdHandle(-11);
        color = GetConsoleMode(stdout, out mode) && SetConsoleMode(stdout, mode | 4);
        while (true)
        {
            Banner();
            string choice;
            bool back = false, custom = false;
            if (Console.IsInputRedirected)
            {
                choice = Console.ReadLine();
                if (choice == null) return;
            }
            else
            {
                var key = Console.ReadKey(true);
                choice = key.Key == ConsoleKey.F2 ? "2" : key.Key == ConsoleKey.Enter ? "" : key.KeyChar.ToString();
                if ((key.Modifiers & ConsoleModifiers.Alt) != 0)
                {
                    custom = true;
                    if (key.Key == ConsoleKey.T) choice = "t";
                    if (key.Key == ConsoleKey.G) choice = "g";
                }
                back = (key.Modifiers & ConsoleModifiers.Shift) != 0;
            }
            try
            {
                switch (choice.Trim().ToLowerInvariant())
                {
                    case "q": return;














                    case "m": selected = (selected + 1) % Models.Length; SaveSettings(); continue;
                    case "d": SelectDevice(); SaveSettings(); continue;
                    case "p": watch = !watch; SaveSettings(); continue;
                    case "f": fast = !fast; SaveSettings(); continue;
                    case "r": repeat = (repeat + (back ? Repeats.Length - 1 : 1)) % Repeats.Length; SaveSettings(); continue;
                    case "t": if (repeat != 1 && repeat != 2) continue; target = custom ? Positive("Match target", target) : Cycle(target, new[] { 1, 2, 3, 5, 10, 20, 50, 100 }, back); SaveSettings(); continue;
                    case "c": challenge = (challenge + (back ? Challenges.Length - 1 : 1)) % Challenges.Length; SaveSettings(); continue;
                    case "g": gems = custom ? Positive("Gem limit", gems) : Cycle(gems, new[] { 10, 25, 50, 100, 200, 500, 1000 }, back); SaveSettings(); continue;
                    case "w":
                        Console.Write("  Paste Discord webhook or leave blank to disable > ");
                        webhook = (Console.ReadLine() ?? "").Trim();
                        SaveSettings();
                        continue;
                    case "x": diagnostics = !diagnostics; SaveSettings(); continue;
                }
                int index;
                if (choice.Length != 0)
                {
                    if (!Int32.TryParse(choice, out index)) continue;
                    if (index < 1 || index > Models.Length) continue;
                    selected = index - 1;
                }
                SaveSettings();
                Run(Models[selected]);
            }
            catch (Exception error) { Console.WriteLine("  " + error.Message); }
            Console.Write("  Enter to return > ");
            if (Console.ReadLine() == null) return;
        }
    }
}


