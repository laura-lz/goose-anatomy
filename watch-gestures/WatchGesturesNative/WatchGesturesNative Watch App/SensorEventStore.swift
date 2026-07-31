import Foundation

actor SensorEventStore {
    let fileURL: URL

    private static let header = "trial,label,stream,t,cm_timestamp,unix_ns,x,y,z\n"
    private var writeHandle: FileHandle?

    init() {
        let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        fileURL = documents.appendingPathComponent("watch_sensor_events.csv")
    }

    func ensureHeader() {
        guard !FileManager.default.fileExists(atPath: fileURL.path) else { return }
        try? Self.header.data(using: .utf8)?.write(to: fileURL, options: .atomic)
    }

    func append(_ events: [SensorEvent], trial: Int, label: String, anchor: ClockAnchor) {
        guard !events.isEmpty else { return }
        ensureHeader()
        let body = events.map { event in
            let t = event.timestamp - anchor.uptimeSeconds
            let unixNS = anchor.wallUnixNS + Int64((t * 1_000_000_000).rounded())
            return [
                "\(trial)",
                label,
                event.stream,
                Self.format(t),
                Self.format(event.timestamp),
                "\(unixNS)",
                Self.format(event.x),
                Self.format(event.y),
                Self.format(event.z),
            ].joined(separator: ",") + "\n"
        }.joined()

        guard let data = body.data(using: .utf8) else { return }
        do {
            if writeHandle == nil {
                let handle = try FileHandle(forWritingTo: fileURL)
                try handle.seekToEnd()
                writeHandle = handle
            }
            try writeHandle?.write(contentsOf: data)
        } catch {
            try? writeHandle?.close()
            writeHandle = nil
        }
    }

    func flush() {
        try? writeHandle?.synchronize()
        try? writeHandle?.close()
        writeHandle = nil
    }

    func reset() {
        flush()
        try? Self.header.data(using: .utf8)?.write(to: fileURL, options: .atomic)
    }

    private static func format(_ value: Double) -> String {
        String(format: "%.9f", value)
    }
}

struct SensorEvent: Sendable {
    let stream: String
    let timestamp: TimeInterval
    let x: Double
    let y: Double
    let z: Double
}

final class SensorEventBuffer: @unchecked Sendable {
    private let lock = NSLock()
    private var events: [SensorEvent] = []

    func append(_ event: SensorEvent) {
        lock.lock()
        events.append(event)
        lock.unlock()
    }

    func drain() -> [SensorEvent] {
        lock.lock()
        let drained = events
        events.removeAll(keepingCapacity: true)
        lock.unlock()
        return drained
    }
}
