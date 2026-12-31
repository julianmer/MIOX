// Asks the installed preview handler for the preview of a file the way Explorer does: finds the
// handler registered for the file's extension, has it created in the preview host (prevhost.exe),
// names the file, hands over a window and waits. Then it says what the window holds (a page: the
// browser control is there; a message: it is not), saves a picture of the window, compares with
// what was expected and checks that unloading takes the browser control away again. With hold
// it keeps the preview, and so the preview host, until the program is ended.
// Usage: PreviewTest <file> <picture.png> page|message|hold [seconds]
// (and PreviewTest thumbnail ...: ThumbnailTest.cs; PreviewTest icon <file> <picture.png> saves
// the icon Explorer shows for a file)

using System;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

namespace Miox
{
    internal static class PreviewTest
    {
        private const string PreviewHandlers = "{8895b1c6-b41f-4c1c-a562-0d564250836f}";
        private const uint LocalServer = 0x4;  // CLSCTX_LOCAL_SERVER: in the preview host

        private delegate bool EnumProc(IntPtr hwnd, IntPtr lParam);

        [DllImport("ole32.dll", PreserveSig = false)]
        [return: MarshalAs(UnmanagedType.IUnknown)]
        private static extern object CoCreateInstance(ref Guid clsid, IntPtr outer, uint context,
                                                      ref Guid iid);

        [DllImport("user32.dll")]
        private static extern bool EnumChildWindows(IntPtr parent, EnumProc callback,
                                                    IntPtr lParam);

        [DllImport("user32.dll", CharSet = CharSet.Unicode)]
        private static extern int GetClassName(IntPtr hwnd, StringBuilder name, int count);

        [DllImport("user32.dll")]
        private static extern bool IsWindowVisible(IntPtr hwnd);

        [STAThread]
        private static int Main(string[] args)
        {
            if (args[0] == "thumbnail")
            {
                return ThumbnailTest.Run(args);
            }
            if (args[0] == "icon")
            {
                using (Icon icon = Icon.ExtractAssociatedIcon(Path.GetFullPath(args[1])))
                using (Bitmap shown = icon.ToBitmap())
                {
                    shown.Save(Path.GetFullPath(args[2]), ImageFormat.Png);
                }
                return 0;
            }
            string file = Path.GetFullPath(args[0]), picture = Path.GetFullPath(args[1]);
            string expected = args[2];
            int seconds = args.Length > 3 ? int.Parse(args[3]) : 60;

            string key = Path.GetExtension(file) + @"\shellex\" + PreviewHandlers;
            var clsid = new Guid((string)Registry.ClassesRoot.OpenSubKey(key).GetValue(""));
            var unknown = new Guid("00000000-0000-0000-C000-000000000046");
            object handler = CoCreateInstance(ref clsid, IntPtr.Zero, LocalServer, ref unknown);
            Console.WriteLine("handler " + clsid + " created in the preview host");

            var window = new Form
            {
                Text = Path.GetFileName(file),
                ClientSize = new Size(960, 720),
                StartPosition = FormStartPosition.Manual,
                Location = new Point(40, 40),
                TopMost = true,
            };
            window.Show();
            ((IInitializeWithFile)handler).Initialize(file, 0);
            var preview = (IPreviewHandler)handler;
            var pane = new RECT { Left = 0, Top = 0, Right = 960, Bottom = 720 };
            preview.SetWindow(window.Handle, ref pane);
            preview.DoPreview();

            // a page is there once the browser control is; a message never brings one
            bool browser = false;
            DateTime end = DateTime.Now.AddSeconds(seconds);
            DateTime settled = DateTime.MaxValue;
            while (DateTime.Now < end && DateTime.Now < settled)
            {
                Application.DoEvents();
                Thread.Sleep(50);
                if (!browser && Browser(window.Handle, true))
                {
                    browser = true;
                    settled = DateTime.Now.AddSeconds(5);  // time to draw the page
                }
                if (expected == "message" && settled == DateTime.MaxValue)
                {
                    settled = DateTime.Now.AddSeconds(15);  // Python has answered by then
                }
            }
            using (var shot = new Bitmap(window.ClientSize.Width, window.ClientSize.Height))
            {
                using (Graphics graphics = Graphics.FromImage(shot))
                {
                    graphics.CopyFromScreen(window.PointToScreen(Point.Empty), Point.Empty,
                                            shot.Size);
                }
                shot.Save(picture, ImageFormat.Png);
            }
            while (expected == "hold")
            {
                Application.DoEvents();
                Thread.Sleep(50);
            }
            preview.Unload();
            for (int turn = 0; turn < 20; turn++)
            {
                Application.DoEvents();
                Thread.Sleep(50);
            }
            bool left = Browser(window.Handle, false);
            Marshal.FinalReleaseComObject(handler);
            window.Close();

            string found = browser ? "page" : "message";
            Console.WriteLine(Path.GetFileName(file) + ": " + found + " (expected " + expected
                              + "), picture " + picture);
            if (left)
            {
                Console.WriteLine("the browser control is still there after unloading");
            }
            return found == expected && !left ? 0 : 1;
        }

        // Whether a window of the browser control lies inside the window (a visible one only).
        private static bool Browser(IntPtr window, bool visible)
        {
            bool found = false;
            EnumChildWindows(window, (hwnd, lParam) =>
            {
                var name = new StringBuilder(256);
                GetClassName(hwnd, name, name.Capacity);
                if (name.ToString().StartsWith("Chrome_WidgetWin")
                    && (!visible || IsWindowVisible(hwnd)))
                {
                    found = true;
                }
                return !found;
            }, IntPtr.Zero);
            return found;
        }
    }
}
