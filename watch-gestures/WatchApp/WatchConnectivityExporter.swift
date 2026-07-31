import Foundation
import WatchConnectivity

final class WatchConnectivityExporter: NSObject, WCSessionDelegate {
    private var activated = false

    func activate() {
        guard WCSession.isSupported(), !activated else { return }
        activated = true
        WCSession.default.delegate = self
        WCSession.default.activate()
    }

    func transfer(file: URL, completion: @escaping (String) -> Void) {
        guard WCSession.isSupported() else {
            completion("WatchConnectivity is unavailable")
            return
        }

        activate()
        guard FileManager.default.fileExists(atPath: file.path) else {
            completion("No CSV file to export")
            return
        }

        let stamp = ISO8601DateFormatter()
            .string(from: Date())
            .replacingOccurrences(of: ":", with: "-")
        let exportURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("watch_gesture_trials_\(stamp).csv")

        do {
            try? FileManager.default.removeItem(at: exportURL)
            try FileManager.default.copyItem(at: file, to: exportURL)
            WCSession.default.transferFile(exportURL, metadata: ["schema": "m1-device-motion-v1"])
            completion("Queued \(exportURL.lastPathComponent) for iPhone")
        } catch {
            completion("Export failed: \(error.localizedDescription)")
        }
    }

    func session(_ session: WCSession, activationDidCompleteWith activationState: WCSessionActivationState, error: Error?) {}
}
