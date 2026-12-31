// Asks Windows for the thumbnail of a file the way Explorer's folder views do (the shell's image
// factory, thumbnails only, no icons), saves the picture when there is one, with its
// transparency, and compares with what was expected (transparent: a picture whose corner lets
// the background through). Usage: PreviewTest thumbnail <file> <picture.png>
// picture|transparent|none

using System;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.Runtime.InteropServices;

namespace Miox
{
    internal static class ThumbnailTest
    {
        private const int ThumbnailOnly = 0x8;  // SIIGBF_THUMBNAILONLY

        [StructLayout(LayoutKind.Sequential)]
        private struct SIZE
        {
            public int Width, Height;
        }

        [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        [Guid("bcc18b79-ba16-442f-80c4-8a59c30c463b")]
        private interface IShellItemImageFactory
        {
            [PreserveSig] int GetImage(SIZE size, int flags, out IntPtr phbm);
        }

        [DllImport("shell32.dll", CharSet = CharSet.Unicode, PreserveSig = false)]
        private static extern void SHCreateItemFromParsingName(
            string path, IntPtr context, ref Guid iid,
            [MarshalAs(UnmanagedType.Interface)] out IShellItemImageFactory item);

        [DllImport("gdi32.dll")]
        private static extern bool DeleteObject(IntPtr handle);

        [StructLayout(LayoutKind.Sequential)]
        private struct BITMAPINFO
        {
            public int Size, Width, Height;  // Height < 0: first row first
            public ushort Planes, BitCount;
            public int Compression, SizeImage, XPelsPerMeter, YPelsPerMeter, Used, Important;
            public int Red, Green, Blue;
        }

        [DllImport("gdi32.dll")]
        private static extern IntPtr CreateCompatibleDC(IntPtr context);

        [DllImport("gdi32.dll")]
        private static extern bool DeleteDC(IntPtr context);

        [DllImport("gdi32.dll")]
        private static extern int GetDIBits(IntPtr context, IntPtr bitmap, uint first, uint rows,
                                            IntPtr pixels, ref BITMAPINFO about, uint colours);

        // The bitmap with its transparency (the fourth byte of each pixel, colours multiplied by
        // it), which Image.FromHbitmap drops. GetDIBits hands the rows over in the order asked
        // for, which the bitmap itself does not tell. A bitmap whose fourth bytes are all zero
        // has no transparency to keep.
        private static Bitmap Picture(IntPtr bitmap)
        {
            Bitmap plain = Image.FromHbitmap(bitmap);
            var picture = new Bitmap(plain.Width, plain.Height, PixelFormat.Format32bppPArgb);
            var about = new BITMAPINFO
            {
                Size = 40, Width = plain.Width, Height = -plain.Height, Planes = 1, BitCount = 32,
            };
            BitmapData pixels = picture.LockBits(new Rectangle(0, 0, plain.Width, plain.Height),
                                                 ImageLockMode.ReadWrite, picture.PixelFormat);
            IntPtr context = CreateCompatibleDC(IntPtr.Zero);
            int rows = GetDIBits(context, bitmap, 0, (uint)plain.Height, pixels.Scan0,
                                 ref about, 0);
            DeleteDC(context);
            bool kept = false;
            int bytes = 4 * plain.Width * plain.Height;
            for (int at = 3; rows == plain.Height && !kept && at < bytes; at += 4)
            {
                kept = Marshal.ReadByte(pixels.Scan0, at) != 0;
            }
            picture.UnlockBits(pixels);
            (kept ? plain : picture).Dispose();
            return kept ? picture : plain;
        }

        internal static int Run(string[] args)
        {
            string file = Path.GetFullPath(args[1]), picture = Path.GetFullPath(args[2]);
            string expected = args[3];
            var iid = typeof(IShellItemImageFactory).GUID;
            SHCreateItemFromParsingName(file, IntPtr.Zero, ref iid, out var factory);
            int status = factory.GetImage(new SIZE { Width = 256, Height = 256 }, ThumbnailOnly,
                                          out IntPtr bitmap);
            string found = "none";
            if (status == 0 && bitmap != IntPtr.Zero)
            {
                using (Bitmap image = Picture(bitmap))
                {
                    image.Save(picture, ImageFormat.Png);
                    found = image.GetPixel(1, 1).A == 0 ? "transparent" : "picture";
                    Console.WriteLine(image.Width + " x " + image.Height + " pixels");
                }
                DeleteObject(bitmap);
            }
            Console.WriteLine(Path.GetFileName(file) + ": thumbnail " + found + " (expected "
                              + expected + "), status 0x" + status.ToString("x8"));
            return found == expected ? 0 : 1;
        }
    }
}
