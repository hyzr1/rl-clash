using System;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Security.Cryptography;

internal static class Helper
{
    private static string HashFile(string file)
    {
        using (var stream = File.OpenRead(file))
        using (var sha = SHA256.Create())
            return BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
    }

    private static void Install(string home)
    {
        Directory.CreateDirectory(home);
        string file = Path.Combine(home, "runtime.zip");
        string runtime = Path.Combine(home, "installed");
        if (File.Exists(Path.Combine(runtime, "ready.txt"))) return;
        ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12;
        using (var output = new FileStream(file, FileMode.OpenOrCreate, FileAccess.Write, FileShare.None))
        {
            if (output.Length > Invite.RuntimeBytes) output.SetLength(0);
            output.Position = output.Length;
            while (output.Position < Invite.RuntimeBytes)
            {
                long start = output.Position;
                long end = Math.Min(start + 16 * 1024 * 1024 - 1, Invite.RuntimeBytes - 1);
                var req = (HttpWebRequest)WebRequest.Create(Invite.Url + "/runtime");
                req.Headers[HttpRequestHeader.Authorization] = "Bearer " + Invite.Token;
                req.AllowAutoRedirect = false;
                req.Timeout = 60000;
                req.ReadWriteTimeout = 60000;
                req.AddRange(start, end);
                using (var response = (HttpWebResponse)req.GetResponse())
                {
                    if (response.StatusCode != HttpStatusCode.PartialContent ||
                        response.Headers[HttpResponseHeader.ContentRange] != "bytes " + start + "-" + end + "/" + Invite.RuntimeBytes)
                        throw new IOException("Package range was unexpected.");
                    using (var input = response.GetResponseStream()) input.CopyTo(output);
                }
                if (output.Position != end + 1) throw new IOException("Package download was incomplete. Open the helper again to resume.");
                Console.Write("\rDownloaded {0:P0} of the simulator runtime.", (double)output.Position / Invite.RuntimeBytes);
            }
        }
        Console.WriteLine();
        if (HashFile(file) != Invite.RuntimeHash)
        {
            File.Delete(file);
            throw new IOException("Package verification failed. The invalid download was removed.");
        }
        string staging = Path.Combine(home, "extract-" + Guid.NewGuid().ToString("N"));
        ZipFile.ExtractToDirectory(file, staging);
        File.WriteAllText(Path.Combine(staging, "ready.txt"), Invite.RuntimeHash);
        Directory.Move(staging, runtime);
        File.Delete(file);
    }

    private static int Main()
    {
        try
        {
            Console.Title = "AQ Drill Remote Helper";
            Console.WriteLine("This helper uses your PC to run simulator evaluations for your host.");
            Console.WriteLine("It starts immediately after you consent and uses CUDA and available simulator threads. Close this window to stop.");
            Console.WriteLine("First launch downloads {0:F1} GB of runtime data. Close the window to stop.", Invite.RuntimeBytes / 1e9);
            Console.Write("Press Y to join this host: ");
            if (Console.ReadKey(true).Key != ConsoleKey.Y) return 0;
            Console.WriteLine();
            string home = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "AQDrillHelper", Invite.RuntimeHash.Substring(0, 16));
            Install(home);
            string runtime = Path.Combine(home, "installed");
            var info = new ProcessStartInfo
            {
                FileName = Path.Combine(runtime, "runtime", "python.exe"),
                Arguments = "-u \"work\\distributed-drill\\remote_worker.py\" --url " + Invite.Url + " --idle 0",
                WorkingDirectory = runtime,
                UseShellExecute = false
            };
            info.EnvironmentVariables["DRILL_INVITE"] = Invite.Token;
            using (var process = Process.Start(info))
            {
                process.WaitForExit();
                int code = process.ExitCode;
                Console.WriteLine("Helper exited with code {0}. Press Enter to close.", code);
                Console.ReadLine();
                return code;
            }
        }
        catch (Exception error)
        {
            Console.Error.WriteLine(error.Message);
            Console.ReadLine();
            return 1;
        }
    }
}

