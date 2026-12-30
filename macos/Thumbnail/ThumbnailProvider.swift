// Finder's thumbnail of an MR data file: the picture `miox thumbnail` draws (the spectrum lines
// of spectroscopy data, the middle slice of an image). The Python of the Quick Look extension
// beside this one runs inside this extension's own process (EmbeddedPython.swift) and stays
// loaded. One file is drawn at a time. A file without a thumbnail (no MR data, another kind of
// data, more than MIOX reads for a thumbnail) makes the request fail, so Finder shows its usual
// icon.

import AppKit
import OSLog
import QuickLookThumbnailing

final class ThumbnailProvider: QLThumbnailProvider {
    private static let log = Logger(subsystem: "io.github.julianmer.miox", category: "thumbnail")
    private static let renders = DispatchQueue(label: "io.github.julianmer.miox.thumbnail")
    private static var python: EmbeddedPython?  // used on the renders queue only

    override func provideThumbnail(for request: QLFileThumbnailRequest,
                                   _ handler: @escaping (QLThumbnailReply?, Error?) -> Void) {
        let file = request.fileURL
        let most = request.maximumSize
        let pixels = Int((max(most.width, most.height) * request.scale).rounded(.up))
        Self.renders.async {
            do {
                let picture = try Self.render(file, pixels: pixels)
                // as large as fits the size asked for, in the picture's own proportions
                let fit = min(most.width / CGFloat(picture.width),
                              most.height / CGFloat(picture.height))
                let size = CGSize(width: CGFloat(picture.width) * fit,
                                  height: CGFloat(picture.height) * fit)
                handler(QLThumbnailReply(contextSize: size, drawing: { context in
                    context.draw(picture, in: CGRect(origin: .zero, size: size))
                    return true
                }), nil)
            } catch {
                Self.log.info("no thumbnail of \(file.lastPathComponent, privacy: .public): \(String(describing: error), privacy: .public)")
                handler(nil, error)
            }
        }
    }

    // Runs on the renders queue: one file at a time.
    private static func render(_ file: URL, pixels: Int) throws -> CGImage {
        if python == nil {
            // one Python in the app: the one inside the Quick Look extension
            let home = Bundle.main.bundleURL.deletingLastPathComponent()
                .appendingPathComponent("MIOXQuickLook.appex/Contents/Resources/python")
            let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            python = try EmbeddedPython(home: home, caches: caches)
        }
        let out = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString).appendingPathExtension("png")
        defer {
            for suffix in ["", ".status", ".log"] {
                try? FileManager.default.removeItem(atPath: out.path + suffix)
            }
        }
        let (status, message) = python!.miox(["thumbnail", file.path, out.path, "--size", String(pixels)],
                                             scratch: out.path)
        guard status == "0", let data = try? Data(contentsOf: out),
              let source = CGImageSourceCreateWithData(data as CFData, nil),
              let picture = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            if status != "2" {  // 2: a kind of file without a thumbnail, nothing went wrong
                let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
                try? "\(file.path)\n\(message)".write(
                    to: caches.appendingPathComponent("last-error.log"), atomically: true,
                    encoding: .utf8)
            }
            throw PreviewError.failed("status \(status): \(message)")
        }
        return picture
    }
}
