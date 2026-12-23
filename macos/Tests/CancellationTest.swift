
// ---- cancellation test (appended to PreviewProvider.swift by build.sh; not part of the app) ----
// Run without Quick Look: arguments are the seconds between requests and the files. It asks for
// the first file and waits for its page, then cancels the current request and asks for the next
// file at that interval, as Quick Look does when files are arrowed through in Finder. Renders are
// counted by the log file each one opens in the temporary folder. Passes when every cancelled
// request is answered at once, the first and the last file get their pages (not the deadline
// page) and fewer renders start than files are asked for (requests cancelled while they wait for
// their turn are skipped). Exits 1 otherwise.

extension PreviewProvider {
    static func testBounded(_ file: URL) async throws -> Data { try await bounded(file) }
}

final class TestRecord: @unchecked Sendable {
    private let lock = NSLock()
    private let start = Date()
    private var cancelledAt: [String: Date] = [:]
    private(set) var answers: [String: String] = [:]  // file: "page", "deadline", "failed: ..."
    private(set) var cancelDelays: [String: Double] = [:]  // file: seconds from cancel to answer
    private(set) var renders = 0

    func log(_ text: String) {
        print(String(format: "%6.2f s  ", Date().timeIntervalSince(start)) + text)
        fflush(stdout)
    }

    func locked<T>(_ body: () -> T) -> T {
        lock.lock()
        defer { lock.unlock() }
        return body()
    }

    func cancel(_ task: Task<Void, Never>, _ name: String) {
        locked { cancelledAt[name] = Date() }
        task.cancel()
    }

    func answered(_ name: String, _ answer: String) {
        locked { answers[name] = answer }
        log("\(answer) \(name)")
    }

    func cancelled(_ name: String) {
        locked { cancelDelays[name] = cancelledAt[name].map { Date().timeIntervalSince($0) } ?? -1 }
        log("cancelled \(name)")
    }

    func rendered() {
        let count = locked { () -> Int in
            renders += 1
            return renders
        }
        log("  render \(count) started")
    }
}

let testArguments = Array(CommandLine.arguments.dropFirst())
let testStep = Double(testArguments[0])!
let testFiles = testArguments.dropFirst().map { URL(fileURLWithPath: $0) }
let testRecord = TestRecord()

let testTemporary = FileManager.default.temporaryDirectory.path
DispatchQueue.global().async {
    var seen = Set<String>()
    while true {
        for name in (try? FileManager.default.contentsOfDirectory(atPath: testTemporary)) ?? []
        where name.hasSuffix(".html.log") && seen.insert(name).inserted {
            testRecord.rendered()
        }
        usleep(5_000)
    }
}

func testAsk(_ file: URL) -> Task<Void, Never> {
    Task.detached {
        let name = file.lastPathComponent
        testRecord.log("asked     \(name)")
        do {
            let page = try await PreviewProvider.testBounded(file)
            let late = String(decoding: page, as: UTF8.self).contains("took longer")
            testRecord.answered(name, late ? "deadline" : "page    ")
        } catch is CancellationError {
            testRecord.cancelled(name)
        } catch {
            testRecord.answered(name, "failed: \(error)")
        }
    }
}

let testDone = DispatchSemaphore(value: 0)
Task.detached {
    await testAsk(testFiles[0]).value
    var current = testAsk(testFiles[1]), currentName = testFiles[1].lastPathComponent
    for file in testFiles.dropFirst(2) {
        try? await Task.sleep(nanoseconds: UInt64(testStep * 1e9))
        testRecord.cancel(current, currentName)
        current = testAsk(file)
        currentName = file.lastPathComponent
    }
    await current.value
    try? await Task.sleep(nanoseconds: 500_000_000)  // the counter's last look
    testDone.signal()
}
testDone.wait()

var testProblems: [String] = []
let testNames = testFiles.map(\.lastPathComponent)
for name in [testNames.first!, testNames.last!] where testRecord.answers[name] != "page    " {
    testProblems.append("\(name): \(testRecord.answers[name] ?? "no answer") instead of its page")
}
for name in testNames.dropFirst().dropLast() {
    guard let delay = testRecord.cancelDelays[name] else {
        testProblems.append("\(name): \(testRecord.answers[name] ?? "no answer") instead of a cancellation")
        continue
    }
    if delay > 0.5 { testProblems.append("\(name): cancellation answered after \(delay) s") }
}
if testRecord.renders >= testFiles.count {
    testProblems.append("\(testRecord.renders) renders for \(testFiles.count) files: no waiting request was skipped")
}
print(testProblems.isEmpty
      ? "cancellation test passed: \(testRecord.renders) renders for \(testFiles.count) files"
      : "cancellation test FAILED:\n  " + testProblems.joined(separator: "\n  "))
exit(testProblems.isEmpty ? 0 : 1)
