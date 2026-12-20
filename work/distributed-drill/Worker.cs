using System;
using System.Diagnostics;
using System.IO;

internal static class DrillWorker
{
    private static int Main(string[] arguments)
    {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        string python = Path.Combine(root, "runtime", "python.exe");
        string worker = Path.Combine(root, "work", "distributed-drill", "pool.py");
        if (!File.Exists(python) || !File.Exists(worker))
        {
            Console.Error.WriteLine("Extract the whole worker bundle and open Drill Worker.exe again.");
            return 1;
        }

        Console.Title = "AQ Drill Pool Worker";
        Console.WriteLine("Runs simulator jobs from a shared folder you trust.");
        Console.WriteLine("Close this window or press Ctrl+C to stop volunteering compute.");
        Console.Write("Shared job folder: ");
        string folder = arguments.Length > 0 ? arguments[0] : (Console.ReadLine() ?? "").Trim();
        if (String.IsNullOrWhiteSpace(folder) || folder.IndexOf('"') >= 0 || !File.Exists(Path.Combine(folder, "job.json")))
        {
            Console.Error.WriteLine("Pick the evaluation folder that contains job.json.");
            return 2;
        }

        Console.Write("Device [CUDA/cpu]: ");
        string device = (Console.ReadLine() ?? "").Trim().ToLowerInvariant();
        if (device == "") device = "cuda";
        if (device != "cuda" && device != "cpu") return 2;
        int threads = ReadNumber("Simulator threads [4]: ", 4, 1, 64);
        int idle = ReadNumber("Seconds idle before starting [180, 0 to run now]: ", 180, 0, 86400);
        if (threads < 1 || idle < 0) return 2;

        var launch = new ProcessStartInfo
        {
            FileName = python,
            Arguments = "-u " + Quote(worker) + " work " + Quote(Path.GetFullPath(folder))
                + " --device " + device + " --threads " + threads + " --idle " + idle,
            WorkingDirectory = root,
            UseShellExecute = false
        };
        using (var child = Process.Start(launch))
        {
            child.WaitForExit();
            if (child.ExitCode != 0)
            {
                Console.WriteLine("Worker exited with code " + child.ExitCode + ". Press Enter to close.");
                Console.ReadLine();
            }
            return child.ExitCode;
        }
    }

    private static string Quote(string path) { return "\"" + path.TrimEnd('\\') + "\""; }

    private static int ReadNumber(string prompt, int fallback, int min, int max)
    {
        Console.Write(prompt);
        string value = (Console.ReadLine() ?? "").Trim();
        if (value == "") return fallback;
        int number;
        return Int32.TryParse(value, out number) && number >= min && number <= max ? number : -1;
    }
}
