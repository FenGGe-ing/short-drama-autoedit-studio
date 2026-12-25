using System;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Windows.Forms;

[assembly: AssemblyTitle("自动剪辑工作台")]
[assembly: AssemblyProduct("自动剪辑工作台")]
[assembly: AssemblyDescription("自动剪辑工作台 v0.4.1-rc.17 便携启动器")]
[assembly: AssemblyVersion("0.4.1.0")]
[assembly: AssemblyFileVersion("0.4.1.0")]
[assembly: AssemblyInformationalVersion("v0.4.1-rc.17")]

internal static class WindowsLauncher
{
    private const string Title = "自动剪辑工作台 v0.4.1-rc.17";

    [STAThread]
    private static int Main(string[] args)
    {
        bool check = args.Length == 1 && args[0] == "--check";
        string root = AppDomain.CurrentDomain.BaseDirectory;
        string python = Path.Combine(root, "runtime", "python", "pythonw.exe");
        string script = Path.Combine(root, "edit_ui.py");

        try
        {
            RequireFile(python);
            RequireFile(script);
            var startup = new ProcessStartInfo
            {
                FileName = python,
                Arguments = "-B -X utf8 \"" + script + "\"" + (check ? " --check-startup" : ""),
                WorkingDirectory = root,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            using (Process child = Process.Start(startup))
            {
                if (!check)
                    return 0;
                child.WaitForExit();
                return child.ExitCode;
            }
        }
        catch (IOException error)
        {
            return StartupError(error.Message, check);
        }
        catch (Win32Exception error)
        {
            return StartupError(error.Message, check);
        }
    }

    private static void RequireFile(string file)
    {
        if (!File.Exists(file))
            throw new FileNotFoundException("找不到启动所需的文件。\n" + file);
    }

    private static int StartupError(string detail, bool check)
    {
        if (!check)
        {
            string message = "无法启动。请完整解压便携包，然后从解压后的目录打开 EXE。\n\n" + detail;
            MessageBox.Show(message, Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
        return 1;
    }
}
