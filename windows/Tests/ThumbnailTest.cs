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

        // what GetObject says of a bitmap that keeps its own pixels, as the shell's do
        [StructLayout(LayoutKind.Sequential)]
        private struct DIBSECTION
        {
            public int Type, Width, Height, WidthBytes;
            public ushort Planes, BitsPixel;
            public IntPtr Bits;
            public int HeaderSize, HeaderWidth, HeaderHeight;  // HeaderHeight > 0: last row first
            public ushort HeaderPlanes, HeaderBitCount;
            public int Compression, SizeImage, XPelsPerMeter, YPelsPerMeter, Used, Important;
            public int Red, Green, Blue;
            public IntPtr Section;
            public int Offset;
        }

        [DllImport("gdi32.dll")]
        private static extern int GetObject(IntPtr handle, int size, out DIBSECTION about);

        // The bitmap with its transparency (the fourth byte of each pixel, colours multiplied by
        // it), which Image.FromHbitmap drops.
        private static Bitmap Picture(IntPtr bitmap)
        {
            int size = Marshal.SizeOf(typeof(DIBSECTION));
            if (GetObject(bitmap, size, out DIBSECTION about) != size || about.BitsPixel != 32)
            {
                return Image.FromHbitmap(bitmap);
            }
            using (var pixels = new Bitmap(about.Width, about.Height, about.WidthBytes,
                                           PixelFormat.Format32bppPArgb, about.Bits))
            {
                var picture = new Bitmap(pixels);
                if (about.HeaderHeight > 0)
                {
                    picture.RotateFlip(RotateFlipType.RotateNoneFlipY);
                }
                return picture;
            }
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
