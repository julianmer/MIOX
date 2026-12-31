// The thumbnail handler: Explorer, in a host process it keeps for thumbnails, hands the file over
// as a stream. The stream is copied to a temporary file under the file's own name, the installed
// Python writes the picture (miox thumbnail) and the picture goes back as a bitmap. A file MIOX
// has no picture for, one over the size limit, a compressed file that is no NIfTI file, a file
// that needs another one beside it and a failure leave the icon Explorer shows anyway.

using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;

namespace Miox
{
    [ComVisible(true), ClassInterface(ClassInterfaceType.None)]
    [Guid("3a0000e8-cc57-422c-b9d6-5b0d13848a3f")]
    public sealed class ThumbnailProvider : IInitializeWithStream, IThumbnailProvider
    {
        private const long Limit = 64L << 20;  // bytes: larger files get no thumbnail from MIOX
        private const int Deadline = 30000;    // milliseconds for Python to write the picture
        private const int Failure = unchecked((int)0x80004005);  // E_FAIL
        private const uint Transparency = 2;   // WTSAT_ARGB: the picture brings its transparency

        private IStream stream;

        public void Initialize(IStream pstream, uint grfMode)
        {
            stream = pstream;
        }

        public void GetThumbnail(uint cx, out IntPtr phbmp, out uint pdwAlpha)
        {
            phbmp = IntPtr.Zero;
            pdwAlpha = Transparency;
            stream.Stat(out var about, 0);
            string name = about.pwcsName ?? "";
            const StringComparison plain = StringComparison.OrdinalIgnoreCase;
            if (about.cbSize > Limit || name == ""
                || (name.EndsWith(".gz", plain) && !name.EndsWith(".nii.gz", plain)))
            {
                throw new COMException("no thumbnail", Failure);
            }
            string folder = Path.Combine(Path.GetTempPath(),
                                         "miox-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(folder);
            try
            {
                string file = Path.Combine(folder, Path.GetFileName(name));
                Copy(file);
                string picture = Path.Combine(folder, "thumbnail.png");
                if (!Draw(file, picture, cx))
                {
                    throw new COMException("no thumbnail", Failure);
                }
                using (var image = new Bitmap(picture))
                {
                    // on a transparent ground, so that the picture's own transparency stays
                    phbmp = image.GetHbitmap(Color.FromArgb(0));  // Explorer frees it
                }
            }
            finally
            {
                try
                {
                    Directory.Delete(folder, true);
                }
                catch (Exception)
                {
                    // left to the system's clean-up of temporary files
                }
            }
        }

        // The stream's bytes into the file.
        private void Copy(string file)
        {
            var buffer = new byte[1 << 20];
            IntPtr count = Marshal.AllocCoTaskMem(sizeof(int));
            try
            {
                using (FileStream output = File.Create(file))
                {
                    while (true)
                    {
                        stream.Read(buffer, buffer.Length, count);
                        int read = Marshal.ReadInt32(count);
                        if (read <= 0)
                        {
                            break;
                        }
                        output.Write(buffer, 0, read);
                    }
                }
            }
            finally
            {
                Marshal.FreeCoTaskMem(count);
            }
        }

        // Has the installed Python write the picture; whether it did.
        private static bool Draw(string file, string picture, uint size)
        {
            string here = Path.GetDirectoryName(typeof(ThumbnailProvider).Assembly.Location);
            string home = Path.Combine(Path.GetDirectoryName(here), "python");
            var start = new ProcessStartInfo(Path.Combine(home, "python.exe"),
                "-I -m miox thumbnail \"" + file + "\" \"" + picture + "\" --size " + size)
            {
                UseShellExecute = false,
                CreateNoWindow = true,
            };
            start.EnvironmentVariables["MPLBACKEND"] = "Agg";
            start.EnvironmentVariables["MPLCONFIGDIR"] = PreviewForm.Fonts();
            using (Process python = Process.Start(start))
            {
                if (!python.WaitForExit(Deadline))
                {
                    python.Kill();
                    python.WaitForExit();
                    return false;
                }
                return python.ExitCode == 0 && File.Exists(picture);
            }
        }
    }
}
