using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;

internal static class Hyper
{
    [DllImport("kernel32.dll")] private static extern IntPtr GetStdHandle(int id);
    [DllImport("kernel32.dll")] private static extern bool GetConsoleMode(IntPtr handle, out uint mode);
    [DllImport("kernel32.dll")] private static extern bool SetConsoleMode(IntPtr handle, uint mode);

    private static readonly string Folder = AppDomain.CurrentDomain.BaseDirectory;
    private static readonly string[] Models = { "40806", "kaggle-g3", "kaggle-rl", "135523", "uc-rl-1344", "bait-rl-1472", "bait-rl-2496", "bait-rl-3904", "bait-rl-5312" };
    private static int selected = 3;
    private static bool color;
    private static int? device;
    private static bool watch, diagnostics;
    private static bool fast = true;
    private static int repeat, challenge;
    private static int target = 1, gems = 100;
    private static string webhook;
    private static readonly string[] Repeats = { "off", "games", "wins", "nonstop" };
    private static readonly string[] Challenges = { "stop", "unlimited", "limit" };

    private static ProcessStartInfo Backend(string args)
    {
        var cache = Path.Combine(Folder, "..", "appdata", "local-model");
        var python = Directory.EnumerateDirectories(cache, "runtime-*")
            .Select(path => Path.Combine(path, "python.exe")).FirstOrDefault(File.Exists);
        if (python == null) throw new FileNotFoundException("Model runtime missing.");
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
        if (String.Equals(input, "a", StringComparison.OrdinalIgnoreCase)) device = null;
        else if (Int32.TryParse(input, out id) && id >= 0) device = id;
    }

    private static void Setting(string key, string label, string value)
    {
        Console.WriteLine("  " + Paint(key, 101, 193, 255) + "  " + label.PadRight(18) + value);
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
        Setting("1", "Log Bait", "40806" + (selected == 0 ? "  ◀" : ""));
        Setting("2", "New Kaggle", "G3 · 1,040 games" + (selected == 1 ? "  ◀" : ""));
        Setting("3", "Old Kaggle", "G1 · 656 games" + (selected == 2 ? "  ◀" : ""));
        Setting("4", "Generalist", "135,523 · 49.3% replay card" + (selected == 3 ? "  ◀" : ""));
        Setting("5", "100-Deck RL", "G4 · 1,344 games" + (selected == 4 ? "  ◀" : ""));
        Setting("6", "Bait League RL", "1,472 games" + (selected == 5 ? "  ◀" : ""));
        Setting("7", "Bait League RL", "2,496 games" + (selected == 6 ? "  ◀" : ""));
        Setting("8", "Bait League RL", "3,904 games" + (selected == 7 ? "  ◀" : ""));
        Setting("9", "Bait League RL", "5,312 games" + (selected == 8 ? "  ◀" : ""));
        Console.WriteLine();
        Setting("D", "MuMu device", device.HasValue ? device.ToString() : "Automatic");
        Setting("P", "Mode", watch ? "Watch" : "Play");
        Setting("F", "Reaction", fast ? "Fast" : "Standard");
        Setting("R", "Repeat", Repeats[repeat] + (watch ? " (paused in Watch)" : ""));
        Setting("T", "Match target", target.ToString());
        Setting("C", "Challenge", Challenges[challenge]);
        Setting("G", "Gem limit", gems.ToString());
        Setting("W", "Discord alerts", String.IsNullOrEmpty(webhook) ? "Off" : "On");
        Setting("X", "Diagnostics", diagnostics ? "On" : "Off");
        Console.WriteLine();
        Console.WriteLine("  Enter start · 1–9 start model · M select next · Q quit");
        Console.WriteLine("  Shift reverses R/T/C/G · Alt+T or Alt+G enters a custom value");
    }

    private static void Run(string model)
    {
        string args = "--full-checkpoint " + model + " --reaction " + (fast ? "fast" : "standard")
            + " --repeat " + (watch ? "off" : Repeats[repeat]) + " --target " + target
            + " --challenge " + Challenges[challenge] + " --gems " + gems
            + (diagnostics ? " --diagnostics" : "")
            + (device.HasValue ? " --device " + device.Value : "") + (watch ? " --watch" : "");
        var info = Backend(args);
        info.RedirectStandardInput = true;
        info.EnvironmentVariables.Remove("ARENA_LAB_DISCORD_WEBHOOK");
        if (!String.IsNullOrEmpty(webhook)) info.EnvironmentVariables["ARENA_LAB_DISCORD_WEBHOOK"] = webhook;
        using (var worker = Process.Start(info))
        {
            Console.WriteLine(Paint("  Live session · Q stops · R stops repeat", 101, 193, 255));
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

    private static void Main()
    {
        Console.OutputEncoding = Encoding.UTF8;
        if (!Console.IsOutputRedirected) Console.Title = "Hyper";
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
                choice = key.Key == ConsoleKey.Enter ? "" : key.KeyChar.ToString();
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
                    case "m": selected = (selected + 1) % Models.Length; continue;
                    case "d": SelectDevice(); continue;
                    case "p": watch = !watch; continue;
                    case "f": fast = !fast; continue;
                    case "r": repeat = (repeat + (back ? Repeats.Length - 1 : 1)) % Repeats.Length; continue;
                    case "t": target = custom ? Positive("Match target", target) : Cycle(target, new[] { 1, 2, 3, 5, 10, 20, 50, 100 }, back); continue;
                    case "c": challenge = (challenge + (back ? Challenges.Length - 1 : 1)) % Challenges.Length; continue;
                    case "g": gems = custom ? Positive("Gem limit", gems) : Cycle(gems, new[] { 10, 25, 50, 100, 200, 500, 1000 }, back); continue;
                    case "w":
                        Console.Write("  Paste Discord webhook or leave blank to disable > ");
                        webhook = (Console.ReadLine() ?? "").Trim();
                        continue;
                    case "x": diagnostics = !diagnostics; continue;
                }
                int index;
                if (choice.Length != 0)
                {
                    if (!Int32.TryParse(choice, out index) || index < 1 || index > Models.Length) continue;
                    selected = index - 1;
                }
                Run(Models[selected]);
            }
            catch (Exception error) { Console.WriteLine("  " + error.Message); }
            Console.Write("  Enter to return > ");
            if (Console.ReadLine() == null) return;
        }
    }
}


