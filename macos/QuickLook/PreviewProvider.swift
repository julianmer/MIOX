// Quick Look preview of MR spectroscopy files. The Python bundled in this extension runs inside
// the extension's own process (EmbeddedPython.swift): MIOX writes the preview page (HTML) into
// the extension's temporary folder, and the interpreter stays loaded, so the next files preview
// without starting Python again. A file MIOX cannot preview makes the request fail, so Finder
// shows its usual icon view.
//
// One file is rendered at a time (one interpreter, one serial queue), and every request has a
// deadline counted from its arrival. When it passes, the request is answered with a short page
// saying so instead of the preview. What the deadline does: it bounds how long Quick Look waits
// for this extension, and a request that gave up while still waiting for its turn is skipped when
// its turn comes; so is a request Quick Look cancelled (another file was selected meanwhile).
// What it does not do: a Python call that has started cannot be stopped from here, so the render
// that ran out of time (or was cancelled) runs on to its end, keeps its memory until then, and
// later requests wait behind it (each up to its own deadline, then they get the same page).

import Foundation
import OSLog
import QuickLookUI
import UniformTypeIdentifiers

// Lets exactly one of several callers go ahead: the render, its deadline or its cancellation
// answers a request.
private final class Once: @unchecked Sendable {
    private let lock = NSLock()
    private var done = false
    private var continuation: CheckedContinuation<Data, Error>?

    var isDone: Bool {
        lock.lock()
        defer { lock.unlock() }
        return done
    }

    // Keeps the continuation that answers the request; false when the request was cancelled before.
    func hold(_ continuation: CheckedContinuation<Data, Error>) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if done { return false }
        self.continuation = continuation
        return true
    }

    // The continuation for the first caller, nil for every later one.
    func claim() -> CheckedContinuation<Data, Error>? {
        lock.lock()
        defer { lock.unlock() }
        if done { return nil }
        done = true
        let held = continuation
        continuation = nil
        return held
    }
}

final class PreviewProvider: QLPreviewProvider, QLPreviewingController {
    private static let log = Logger(subsystem: "io.github.julianmer.miox", category: "preview")
    private static let renders = DispatchQueue(label: "io.github.julianmer.miox.render")
    private static let deadline: TimeInterval = 30  // seconds a request waits for its page
    private static var python: EmbeddedPython?  // used on the renders queue only

    func providePreview(for request: QLFilePreviewRequest) async throws -> QLPreviewReply {
        let file = request.fileURL
        Self.log.info("preview of \(file.lastPathComponent, privacy: .public)")
        let page: Data
        do {
            page = try await Self.bounded(file)
        } catch {
            Self.log.error("no preview: \(String(describing: error), privacy: .public)")
            throw error
        }
        return QLPreviewReply(dataOfContentType: .html, contentSize: CGSize(width: 960, height: 720)) { _ in
            page
        }
    }

    // The page of the file, or the page saying that it took too long, whichever comes first;
    // nothing when Quick Look cancels the request (another file was selected).
    private static func bounded(_ file: URL) async throws -> Data {
        let once = Once()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Data, Error>) in
                guard once.hold(continuation) else {
                    return continuation.resume(throwing: CancellationError())
                }
                renders.async {
                    if once.isDone { return }  // gave up while waiting for its turn: nothing to render
                    let result = Result(catching: { try render(file) })
                    once.claim()?.resume(with: result)
                }
                DispatchQueue.global().asyncAfter(deadline: .now() + deadline) {
                    if let continuation = once.claim() {
                        log.error("no preview of \(file.lastPathComponent, privacy: .public) within the deadline")
                        continuation.resume(returning: tooLong(file))
                    }
                }
            }
        } onCancel: {
            once.claim()?.resume(throwing: CancellationError())
        }
    }

    private static func tooLong(_ file: URL) -> Data {
        let name = file.lastPathComponent
            .replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;")
        let page = """
            <!doctype html><html><head><meta charset="utf-8">
            <meta name="color-scheme" content="light dark"><style>
            body { margin: 22px 26px; font: 13px/1.45 -apple-system, sans-serif; }
            h1 { font-size: 15px; font-weight: 600; margin: 0; }
            p { color: #6e6e73; }
            </style></head><body><h1>\(name)</h1>
            <p>The preview took longer than \(Int(deadline)) seconds and is not shown. This file,
            or one previewed just before it, is still being read; previews of other files may wait
            until that has ended. To view the file, run in Terminal: miox view (and its path).</p>
            </body></html>
            """
        return Data(page.utf8)
    }

    // Runs on the renders queue: one file at a time.
    private static func render(_ file: URL) throws -> Data {
        if python == nil {
            guard let resources = Bundle.main.resourceURL else {
                throw PreviewError.pythonMissing("no resources")
            }
            let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            python = try EmbeddedPython(home: resources.appendingPathComponent("python"),
                                        caches: caches)
        }
        let out = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString).appendingPathExtension("html")
        defer {
            for suffix in ["", ".status", ".log"] {
                try? FileManager.default.removeItem(atPath: out.path + suffix)
            }
        }
        let (status, message) = python!.miox(["preview", file.path, "--to", out.path],
                                             scratch: out.path)
        guard status == "0", let data = try? Data(contentsOf: out) else {
            let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            try? "\(file.path)\n\(message)".write(to: caches.appendingPathComponent("last-error.log"),
                                                    atomically: true, encoding: .utf8)
            throw PreviewError.failed("status \(status): \(message)")
        }
        return data
    }
}
