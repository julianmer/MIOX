// Quick Look preview of MR spectroscopy files. The Python bundled in this extension runs inside
// the extension's own process (a sandboxed extension may not start other programs): libpython is
// loaded once, MIOX writes the preview page (HTML) into the extension's temporary folder, and the
// interpreter stays loaded, so the next files preview without starting Python again. A file MIOX
// cannot preview makes the request fail, so Finder shows its usual icon view.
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

enum PreviewError: Error {
    case pythonMissing(String)
    case failed(String)
}

// The embedded interpreter: Python's C API reached through dlopen/dlsym.
final class EmbeddedPython {
    private typealias RunString = @convention(c) (UnsafePointer<CChar>) -> Int32
    private typealias GILEnsure = @convention(c) () -> Int32
    private typealias GILRelease = @convention(c) (Int32) -> Void

    private let runString: RunString
    private let ensure: GILEnsure
    private let release: GILRelease

    init(home: URL, caches: URL) throws {
        // the library of whichever Python the bundle holds (libpython3.<minor>.dylib)
        let lib = home.appendingPathComponent("lib")
        let names = (try? FileManager.default.contentsOfDirectory(atPath: lib.path)) ?? []
        let found = names.first { $0.hasPrefix("libpython3.") && $0.hasSuffix(".dylib") }
        guard let name = found else {
            throw PreviewError.pythonMissing("no libpython3.*.dylib in \(lib.path)")
        }
        let library = lib.appendingPathComponent(name).path
        guard let handle = dlopen(library, RTLD_NOW | RTLD_GLOBAL) else {
            throw PreviewError.pythonMissing(String(cString: dlerror()))
        }
        func symbol<T>(_ name: String, _ type: T.Type) throws -> T {
            guard let pointer = dlsym(handle, name) else { throw PreviewError.pythonMissing(name) }
            return unsafeBitCast(pointer, to: type)
        }
        setenv("PYTHONHOME", home.path, 1)
        setenv("PYTHONNOUSERSITE", "1", 1)
        setenv("PYTHONDONTWRITEBYTECODE", "1", 1)
        setenv("MPLCONFIGDIR", caches.appendingPathComponent("matplotlib").path, 1)
        setenv("MPLBACKEND", "Agg", 1)
        let initialize = try symbol("Py_InitializeEx", (@convention(c) (Int32) -> Void).self)
        let saveThread = try symbol("PyEval_SaveThread", (@convention(c) () -> OpaquePointer?).self)
        runString = try symbol("PyRun_SimpleString", RunString.self)
        ensure = try symbol("PyGILState_Ensure", GILEnsure.self)
        release = try symbol("PyGILState_Release", GILRelease.self)
        initialize(0)  // no signal handlers: they belong to the host
        _ = saveThread()  // let any thread take the interpreter lock
    }

    func run(_ code: String) -> Int32 {
        let state = ensure()
        defer { release(state) }
        return runString(code)
    }
}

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
        let code = """
            import sys
            log = open(\(literal(out.path + ".log")), "w")
            sys.stderr = log
            try:
                import miox.cli
                status = miox.cli.main(["preview", \(literal(file.path)), "--to", \(literal(out.path))])
            except BaseException:
                import traceback
                traceback.print_exc(file=log)
                status = 1
            sys.stderr = sys.__stderr__
            log.close()
            open(\(literal(out.path + ".status")), "w").write(str(status))
            """
        _ = python!.run(code)
        let status = (try? String(contentsOfFile: out.path + ".status", encoding: .utf8)) ?? "?"
        guard status == "0", let data = try? Data(contentsOf: out) else {
            let message = (try? String(contentsOfFile: out.path + ".log", encoding: .utf8)) ?? ""
            let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            try? "\(file.path)\n\(message)".write(to: caches.appendingPathComponent("last-error.log"),
                                                    atomically: true, encoding: .utf8)
            throw PreviewError.failed("status \(status): \(message)")
        }
        return data
    }

    // a Python string literal: JSON strings are valid Python (slashes left unescaped)
    private static func literal(_ text: String) -> String {
        let data = try! JSONSerialization.data(withJSONObject: [text], options: .withoutEscapingSlashes)
        return String(String(data: data, encoding: .utf8)!.dropFirst().dropLast())
    }
}
