import CoreMotion
import Foundation

actor CSVStore {
    let fileURL: URL

    private static let header = "trial,label,t,gravx,gravy,gravz,rrx,rry,rrz,uax,uay,uaz\n"

    init() {
        let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        fileURL = documents.appendingPathComponent("watch_gesture_trials.csv")
    }

    func ensureHeader() {
        guard !FileManager.default.fileExists(atPath: fileURL.path) else { return }
        try? Self.header.data(using: .utf8)?.write(to: fileURL, options: .atomic)
    }

    func append(_ rows: [CSVSampleRow]) {
        guard !rows.isEmpty else { return }
        ensureHeader()
        let body = rows.map(\.csvLine).joined()
        guard let data = body.data(using: .utf8) else { return }

        do {
            let handle = try FileHandle(forWritingTo: fileURL)
            try handle.seekToEnd()
            try handle.write(contentsOf: data)
            try handle.close()
        } catch {
            try? data.write(to: fileURL, options: .atomic)
        }
    }

    func rowCount() -> Int {
        guard
            let data = try? Data(contentsOf: fileURL),
            let text = String(data: data, encoding: .utf8)
        else {
            return 0
        }

        return max(0, text.split(separator: "\n", omittingEmptySubsequences: true).count - 1)
    }
}

struct CSVSampleRow {
    let trial: Int
    let label: String
    let t: TimeInterval
    let gravity: CMAcceleration
    let rotationRate: CMRotationRate
    let userAcceleration: CMAcceleration

    var csvLine: String {
        [
            "\(trial)",
            label,
            format(t),
            format(gravity.x),
            format(gravity.y),
            format(gravity.z),
            format(rotationRate.x),
            format(rotationRate.y),
            format(rotationRate.z),
            format(userAcceleration.x),
            format(userAcceleration.y),
            format(userAcceleration.z)
        ].joined(separator: ",") + "\n"
    }

    private func format(_ value: Double) -> String {
        String(format: "%.9f", value)
    }
}
