// Asks the system for the thumbnails of files, as Finder does, and saves them as PNG files: a
// check of the installed thumbnail extension (macos/build.sh --install). Only real thumbnails
// count: a file the extension declines is reported as having none (Finder then shows its icon).
// Build and run: swiftc -O -o thumbnails macos/Tests/ThumbnailTest.swift
//                ./thumbnails <folder for the pictures> <pixels> <file> ...

import AppKit
import QuickLookThumbnailing

let arguments = CommandLine.arguments
let out = URL(fileURLWithPath: arguments[1])
let side = CGFloat(Int(arguments[2])!)
let group = DispatchGroup()
for path in arguments.dropFirst(3) {
    let file = URL(fileURLWithPath: path)
    let request = QLThumbnailGenerator.Request(fileAt: file, size: CGSize(width: side, height: side),
                                               scale: 1, representationTypes: .thumbnail)
    group.enter()
    QLThumbnailGenerator.shared.generateBestRepresentation(for: request) { thumbnail, error in
        defer { group.leave() }
        guard let thumbnail = thumbnail else {
            print("\(file.lastPathComponent): no thumbnail (\(error?.localizedDescription ?? "?"))")
            return
        }
        let picture = NSBitmapImageRep(cgImage: thumbnail.cgImage)
        let name = out.appendingPathComponent(file.lastPathComponent + ".png")
        try? picture.representation(using: .png, properties: [:])?.write(to: name)
        print("\(file.lastPathComponent): \(thumbnail.cgImage.width) x \(thumbnail.cgImage.height)")
    }
}
group.wait()
