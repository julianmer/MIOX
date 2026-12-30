// The Python bundled in the app, run inside an extension's own process (a sandboxed extension
// may not start other programs): libpython is loaded once and stays loaded, so only the first
// file of an extension's life waits for Python and its libraries. Shared by the Quick Look
// preview and the thumbnail extension; each loads it into its own process.

import Foundation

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
        // matplotlib's font list as the bundle brings it, unless one is there: without a list
        // the first picture waits many seconds while matplotlib lists the fonts of the Mac
        let fonts = caches.appendingPathComponent("matplotlib")
        try? FileManager.default.createDirectory(at: fonts, withIntermediateDirectories: true)
        let brought = (try? FileManager.default.contentsOfDirectory(atPath: home.path)) ?? []
        for list in brought where list.hasPrefix("fontlist-") {
            try? FileManager.default.copyItem(at: home.appendingPathComponent(list),
                                              to: fonts.appendingPathComponent(list))
        }
        setenv("MPLCONFIGDIR", fonts.path, 1)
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
    // Runs the miox command line with these arguments inside the interpreter. Returns its exit
    // status and what it wrote to standard error, which pass through the files scratch.status
    // and scratch.log: the caller removes them.
    func miox(_ arguments: [String], scratch: String) -> (status: String, message: String) {
        let code = """
            import sys
            log = open(\(Self.literal(scratch + ".log")), "w")
            sys.stderr = log
            try:
                import miox.cli
                status = miox.cli.main([\(arguments.map(Self.literal).joined(separator: ", "))])
            except BaseException:
                import traceback
                traceback.print_exc(file=log)
                status = 1
            sys.stderr = sys.__stderr__
            log.close()
            open(\(Self.literal(scratch + ".status")), "w").write(str(status))
            """
        _ = run(code)
        return ((try? String(contentsOfFile: scratch + ".status", encoding: .utf8)) ?? "?",
                (try? String(contentsOfFile: scratch + ".log", encoding: .utf8)) ?? "")
    }

    // a Python string literal: JSON strings are valid Python (slashes left unescaped)
    private static func literal(_ text: String) -> String {
        let data = try! JSONSerialization.data(withJSONObject: [text], options: .withoutEscapingSlashes)
        return String(String(data: data, encoding: .utf8)!.dropFirst().dropLast())
    }
}
