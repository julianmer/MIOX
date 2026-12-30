// Explorer's preview pane for MR data. Explorer creates PreviewHandler in its preview host
// (prevhost.exe), names the file and hands over a window. The Python installed beside this
// library writes the Quick Look page of the file (miox preview --to page.html) in a process of its
// own, and a WebView2 control shows the page. A file MIOX has no page for, a failure and a render
// of more than thirty seconds are answered with a line of text; selecting another file ends the
// render that is running.

using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using System.Windows.Forms;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

namespace Miox
{
    [ComVisible(true), ClassInterface(ClassInterfaceType.None)]
    [Guid("bb64d488-3ae1-46f4-badb-be075220336c")]
    public sealed class PreviewHandler : IPreviewHandler, IInitializeWithFile, IObjectWithSite,
                                         IOleWindow
    {
        private readonly PreviewForm form = new PreviewForm();
        private IntPtr parent;
        private Rectangle bounds;
        private string file;
        private object site;

        // The preview host calls from any of its threads; the window and the browser control
        // belong to the thread that made them, so everything that touches them runs there.
        private void OnWindow(Action action)
        {
            if (form.InvokeRequired)
            {
                form.Invoke(action);
            }
            else
            {
                action();
            }
        }

        public void Initialize(string pszFilePath, uint grfMode)
        {
            file = pszFilePath;
        }

        public void SetWindow(IntPtr hwnd, ref RECT rect)
        {
            parent = hwnd;
            bounds = Rectangle.FromLTRB(rect.Left, rect.Top, rect.Right, rect.Bottom);
            OnWindow(() => form.Place(parent, bounds));
        }

        public void SetRect(ref RECT rect)
        {
            bounds = Rectangle.FromLTRB(rect.Left, rect.Top, rect.Right, rect.Bottom);
            OnWindow(() => form.Place(parent, bounds));
        }

        public void DoPreview()
        {
            OnWindow(() =>
            {
                form.Place(parent, bounds);
                form.Visible = true;
                form.Preview(file);
            });
        }

        public void Unload()
        {
            OnWindow(() =>
            {
                form.Release();
                form.Visible = false;
            });
            file = null;
        }

        public void SetFocus()
        {
            OnWindow(() => form.Focus());
        }

        public void QueryFocus(out IntPtr phwnd)
        {
            IntPtr focus = IntPtr.Zero;
            OnWindow(() => focus = PreviewForm.GetFocus());
            phwnd = focus;
        }

        public uint TranslateAccelerator(ref MSG pmsg)
        {
            return 1;  // S_FALSE: no key is handled here
        }

        public void SetSite(object pUnkSite)
        {
            site = pUnkSite;
        }

        public void GetSite(ref Guid riid, out object ppvSite)
        {
            ppvSite = site;
        }

        public void GetWindow(out IntPtr phwnd)
        {
            IntPtr window = IntPtr.Zero;
            OnWindow(() => window = form.Handle);
            phwnd = window;
        }

        public void ContextSensitiveHelp(bool fEnterMode)
        {
            throw new NotImplementedException();
        }
    }

    // The window inside Explorer's pane: a line of text until the page is there, then the page.
    internal sealed class PreviewForm : Form
    {
        private const int Deadline = 30;  // seconds a file may take
        private static bool loaderSet;

        private readonly Label message = new Label();
        private readonly Timer deadline = new Timer();
        private WebView2 view;
        private Process python;
        private string page;
        private int request;  // counts the files asked for: an answer to an earlier one is dropped

        [DllImport("user32.dll")]
        internal static extern IntPtr GetFocus();

        [DllImport("user32.dll")]
        private static extern IntPtr SetParent(IntPtr child, IntPtr parent);

        [DllImport("user32.dll")]
        private static extern bool IsWindow(IntPtr hwnd);

        [DllImport("user32.dll")]
        private static extern int GetWindowLong(IntPtr hwnd, int index);

        [DllImport("user32.dll")]
        private static extern int SetWindowLong(IntPtr hwnd, int index, int value);

        internal PreviewForm()
        {
            FormBorderStyle = FormBorderStyle.None;
            ShowInTaskbar = false;
            Visible = false;
            BackColor = SystemColors.Window;
            message.Dock = DockStyle.Fill;
            message.TextAlign = ContentAlignment.MiddleCenter;
            message.ForeColor = SystemColors.GrayText;
            message.Padding = new Padding(24);
            Controls.Add(message);
            deadline.Interval = Deadline * 1000;
            deadline.Tick += (sender, e) => TooLong();
            IntPtr created = Handle;  // the window exists from here on
        }

        // Makes this window a child of Explorer's and gives it the pane's rectangle.
        internal void Place(IntPtr parent, Rectangle bounds)
        {
            if (parent == IntPtr.Zero || !IsWindow(parent))
            {
                return;
            }
            const int style = -16, child = 0x40000000;
            int now = GetWindowLong(Handle, style);
            if ((now & child) == 0)
            {
                SetWindowLong(Handle, style, now | child);
            }
            SetParent(Handle, parent);
            Bounds = bounds;
        }

        internal void Preview(string file)
        {
            Clear();
            int mine = request;
            Say("Reading " + Path.GetFileName(file) + " \u2026");
            string here = Path.GetDirectoryName(typeof(PreviewForm).Assembly.Location);
            string home = Path.Combine(Path.GetDirectoryName(here), "python");
            page = Path.Combine(Path.GetTempPath(),
                                "miox-" + Guid.NewGuid().ToString("N") + ".html");
            var start = new ProcessStartInfo(Path.Combine(home, "python.exe"),
                "-I -m miox preview \"" + file + "\" --to \"" + page + "\"")
            {
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardError = true,
            };
            start.EnvironmentVariables["MPLBACKEND"] = "Agg";
            start.EnvironmentVariables["MPLCONFIGDIR"] = Fonts();
            Process process;
            try
            {
                process = Process.Start(start);
            }
            catch (Exception e)
            {
                Failed(file, "MIOX could not start its Python: " + e.Message);
                return;
            }
            python = process;
            deadline.Start();
            string made = page;
            Task.Run(() =>
            {
                string said = process.StandardError.ReadToEnd();
                process.WaitForExit();
                int status = process.ExitCode;
                BeginInvoke((Action)(() => Answer(mine, file, made, status, said)));
            });
        }

        // On the window's thread, when Python has ended.
        private void Answer(int mine, string file, string made, int status, string said)
        {
            if (mine != request)
            {
                return;  // another file was selected meanwhile, or this one took too long
            }
            deadline.Stop();
            python = null;
            if (status == 0 && File.Exists(made))
            {
                Display(mine, made);
            }
            else if (status == 2)
            {
                Say("MIOX has no preview for " + Path.GetFileName(file) + ".");
            }
            else
            {
                Failed(file, "MIOX could not read " + Path.GetFileName(file) + ".\n\n"
                             + said.Trim());
            }
        }

        private async void Display(int mine, string made)
        {
            try
            {
                if (view == null)
                {
                    if (!loaderSet)
                    {
                        // WebView2Loader.dll lies below this library, not beside prevhost.exe
                        loaderSet = true;
                        CoreWebView2Environment.SetLoaderDllFolderPath(Path.Combine(
                            Path.GetDirectoryName(typeof(PreviewForm).Assembly.Location),
                            "runtimes", "win-x64", "native"));
                    }
                    var environment = await CoreWebView2Environment.CreateAsync(
                        null, Data("WebView2"));
                    if (mine != request)
                    {
                        return;  // unloaded meanwhile, or another file was selected
                    }
                    var created = new WebView2 { Dock = DockStyle.Fill, Visible = false };
                    Controls.Add(created);
                    await created.EnsureCoreWebView2Async(environment);
                    if (created.IsDisposed)
                    {
                        return;  // unloaded meanwhile
                    }
                    created.CoreWebView2.Settings.AreDefaultContextMenusEnabled = false;
                    created.CoreWebView2.Settings.AreDevToolsEnabled = false;
                    created.CoreWebView2.Settings.IsStatusBarEnabled = false;
                    view = created;
                }
                if (mine != request)
                {
                    return;
                }
                view.CoreWebView2.Navigate(new Uri(made).AbsoluteUri);
                view.Visible = true;
                view.BringToFront();
            }
            catch (Exception e)
            {
                if (mine != request)
                {
                    return;  // unloaded meanwhile, or another file was selected
                }
                Failed(made, "MIOX could not show the preview: the Microsoft Edge WebView2 Runtime "
                             + "is missing or did not start.\n\n" + e.Message);
            }
        }

        private void TooLong()
        {
            Clear();
            Say("The preview took longer than " + Deadline + " seconds and is not shown. "
                + "To view the file, run: miox view (and its path).");
        }

        // Ends what is running for the last file and forgets its page.
        internal void Clear()
        {
            request++;
            deadline.Stop();
            if (python != null)
            {
                try
                {
                    python.Kill();
                }
                catch (Exception)
                {
                    // it ended by itself
                }
                python = null;
            }
            if (view != null)
            {
                view.Visible = false;
                view.CoreWebView2.Navigate("about:blank");
            }
            if (page != null)
            {
                try
                {
                    File.Delete(page);
                }
                catch (IOException)
                {
                    // still open in the view: left to the system's clean-up of temporary files
                }
                page = null;
            }
            Say("");
        }

        // Clears, and ends the browser control with its processes: Explorer makes a handler for
        // every file it shows, and a control that is only hidden stays as long as the preview host.
        internal void Release()
        {
            Clear();
            view = null;
            for (int at = Controls.Count - 1; at >= 0; at--)
            {
                if (Controls[at] is WebView2 browser)
                {
                    Controls.RemoveAt(at);
                    browser.Dispose();
                }
            }
        }

        private void Say(string text)
        {
            message.Text = text;
        }

        // Says what went wrong and keeps it in last-error.log for whoever looks into it.
        private void Failed(string file, string text)
        {
            Say(text);
            try
            {
                File.WriteAllText(Path.Combine(Data(""), "last-error.log"),
                                  file + "\n" + text + "\n");
            }
            catch (Exception)
            {
                // the text in the pane has to do
            }
        }

        internal static string Data(string name)
        {
            string folder = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "MIOX",
                name);
            Directory.CreateDirectory(folder);
            return folder;
        }

        // The folder matplotlib keeps its font list in, holding the list the installer brought:
        // matplotlib would otherwise list the fonts of the computer before its first picture.
        internal static string Fonts()
        {
            string folder = Data("matplotlib");
            string here = Path.GetDirectoryName(typeof(PreviewForm).Assembly.Location);
            string home = Path.Combine(Path.GetDirectoryName(here), "python");
            try
            {
                foreach (string list in Directory.GetFiles(home, "fontlist-*.json"))
                {
                    string copy = Path.Combine(folder, Path.GetFileName(list));
                    if (!File.Exists(copy))
                    {
                        File.Copy(list, copy);
                    }
                }
            }
            catch (IOException)
            {
                // matplotlib then makes the list itself
            }
            return folder;
        }
    }
}
