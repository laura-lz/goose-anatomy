import Foundation

actor CSVStore {
    let fileURL: URL

    private static let header = "trial,label,t,gravx,gravy,gravz,rrx,rry,rrz,uax,uay,uaz\n"
    private var writeHandle: FileHandle?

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

    func summary() -> CSVSummary {
        guard
            let data = try? Data(contentsOf: fileURL),
            let text = String(data: data, encoding: .utf8)
        else {
            return CSVSummary(rowCount: 0, trialCount: 0, maxTrialID: 0)
        }

        let rows = text.split(separator: "\n", omittingEmptySubsequences: true).dropFirst()
        let trialIDs = Set(rows.compactMap { row in
            row.split(separator: ",", maxSplits: 1, omittingEmptySubsequences: false)
                .first
                .flatMap { Int($0) }
        })

        return CSVSummary(
            rowCount: rows.count,
            trialCount: trialIDs.count,
            maxTrialID: trialIDs.max() ?? 0
        )
    }
}

struct CSVSummary: Sendable {
    let rowCount: Int
    let trialCount: Int
    let maxTrialID: Int
}

struct CSVSampleRow {
    let trial: Int
    let label: String
    let t: TimeInterval
    let gravx: Double
    let gravy: Double
    let gravz: Double
    let rrx: Double
    let rry: Double
    let rrz: Double
    let uax: Double
    let uay: Double
    let uaz: Double

    nonisolated var csvLine: String {
        [
            "\(trial)",
            label,
            format(t),
            format(gravx),
            format(gravy),
            format(gravz),
            format(rrx),
            format(rry),
            format(rrz),
            format(uax),
            format(uay),
            format(uaz)
        ].joined(separator: ",") + "\n"
    }

    private nonisolated func format(_ value: Double) -> String {
        String(format: "%.9f", value)
    }
}
