using System;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Windows.Forms;

[assembly: AssemblyTitle("自动剪辑工作台")]
[assembly: AssemblyProduct("自动剪辑工作台")]
[assembly: AssemblyDescription("自动剪辑工作台 v0.4.1-rc.20 便携启动器")]
[assembly: AssemblyVersion("0.4.1.0")]
[assembly: AssemblyFileVersion("0.4.1.0")]
[assembly: AssemblyInformationalVersion("v0.4.1-rc.20")]

internal static class WindowsLauncher
{
    private const string Title = "自动剪辑工作台 v0.4.1-rc.20";

    [STAThread]
    private static int Main(string[] args)
    {
        bool uiCheck = args.Length == 1 && args[0] == "--check-ui";
        bool check = uiCheck || (args.Length == 1 && args[0] == "--check");
        try
        {
            string root = AppDomain.CurrentDomain.BaseDirectory;
            string python = Path.Combine(root, "runtime", "python", "pythonw.exe");
            string script = Path.Combine(root, "edit_ui.py");
            RequireFile(python);
            RequireFile(script);
            var startup = new ProcessStartInfo
            {
                FileName = python,
                Arguments = "-I -B -X utf8 \"" + script + "\"" +
                    (uiCheck ? " --check-ui" : check ? " --check-startup" : ""),
                WorkingDirectory = root,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            using (Process child = Process.Start(startup))
            {
                if (!check)
                    return ObserveStartup(child);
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
        catch (UnauthorizedAccessException error)
        {
            return StartupError(error.Message, check);
        }
    }

    private static int ObserveStartup(Process child)
    {
        // pythonw has no console. Detect a crash before the first window without
        // delaying the child, duplicating its dialogs or waiting for the user to quit.
        var elapsed = Stopwatch.StartNew();
        while (!child.WaitForExit(100))
        {
            if (elapsed.ElapsedMilliseconds >= 30000)
                return 0;
            try
            {
                child.Refresh();
                if (child.MainWindowHandle != IntPtr.Zero)
                    return 0;
            }
            catch (InvalidOperationException)
            {
                // The child can exit between WaitForExit and MainWindowHandle.
                if (!child.HasExited)
                    return 0;
            }
            catch (Win32Exception)
            {
                // A restricted desktop can prevent window enumeration.
                if (!child.HasExited)
                    return 0;
            }
        }
        int code = child.ExitCode;
        if (code == 0)
            return 0;
        return StartupError(
            "界面进程在窗口打开前退出，错误码 0x" + code.ToString("X8") + "。\n" +
            "请运行「校验公测包.cmd」检查文件。", false);
    }

    private static void RequireFile(string file)
    {
        if (!File.Exists(file))
            throw new FileNotFoundException("找不到启动所需的文件。\n" + file);
        if (new FileInfo(file).Length == 0)
            throw new IOException("启动所需的文件为空。\n" + file);
    }

    private static int StartupError(string detail, bool check)
    {
        if (!check)
        {
            string message = "无法启动。\n" + detail + "\n\n请从完整免安装包目录启动。" +
                "使用累计更新时，请先将「更新文件」里的全部内容合并到完整包根目录。";
            MessageBox.Show(message, Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
        return 1;
    }
}
