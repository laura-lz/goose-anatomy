import Foundation
import WatchConnectivity

@MainActor
final class WatchConnectivityExporter: NSObject, WCSessionDelegate {
    private var activated = false
    private var pendingTransfers: [ObjectIdentifier: PendingTransfer] = [:]
    private var transferGroups: [UUID: TransferGroup] = [:]

    func activate() {
        guard WCSession.isSupported(), !activated else { return }
        activated = true
        WCSession.default.delegate = self
        WCSession.default.activate()
    }

    @discardableResult
    func transfer(files: [URL], completion: @escaping (String) -> Void) -> Bool {
        guard WCSession.isSupported() else {
            completion("WatchConnectivity is unavailable")
            return false
        }

        activate()
        guard WCSession.default.isCompanionAppInstalled else {
            completion("iPhone companion app is not installed")
            return false
        }
        guard !files.isEmpty, files.allSatisfy({ FileManager.default.fileExists(atPath: $0.path) }) else {
            completion("Capture files are missing")
            return false
        }

        let stamp = ISO8601DateFormatter()
            .string(from: Date())
            .replacingOccurrences(of: ":", with: "-")
        var exportURLs: [URL] = []
        do {
            for file in files {
                let stem = file.deletingPathExtension().lastPathComponent
                let exportURL = FileManager.default.temporaryDirectory
                    .appendingPathComponent("\(stem)_\(stamp).\(file.pathExtension)")

                try? FileManager.default.removeItem(at: exportURL)
                try FileManager.default.copyItem(at: file, to: exportURL)
                exportURLs.append(exportURL)
            }

            let groupID = UUID()
            transferGroups[groupID] = TransferGroup(remaining: exportURLs.count, failures: [], completion: completion)
            for exportURL in exportURLs {
                let transfer = WCSession.default.transferFile(
                    exportURL,
                    metadata: ["schema": exportURL.pathExtension == "csv" ? "m1-device-motion-v1" : "watch-gesture-trial-timing-v1"]
                )
                pendingTransfers[ObjectIdentifier(transfer)] = PendingTransfer(
                    temporaryURL: exportURL,
                    groupID: groupID
                )
            }
            completion("Queued capture files for iPhone")
            return true
        } catch {
            for exportURL in exportURLs {
                try? FileManager.default.removeItem(at: exportURL)
            }
            completion("Export failed: \(error.localizedDescription)")
            return false
        }
    }

    nonisolated func session(
        _ session: WCSession,
        activationDidCompleteWith activationState: WCSessionActivationState,
        error: Error?
    ) {}

    nonisolated func session(
        _ session: WCSession,
        didFinish fileTransfer: WCSessionFileTransfer,
        error: Error?
    ) {
        Task { @MainActor [weak self] in
            guard
                let self,
                let pending = pendingTransfers.removeValue(forKey: ObjectIdentifier(fileTransfer)),
                var group = transferGroups[pending.groupID]
            else { return }

            if let error {
                group.failures.append(error.localizedDescription)
            } else {
                try? FileManager.default.removeItem(at: pending.temporaryURL)
            }
            group.remaining -= 1

            if group.remaining == 0 {
                transferGroups.removeValue(forKey: pending.groupID)
                if group.failures.isEmpty {
                    group.completion("Delivered capture files to iPhone")
                } else {
                    group.completion("Export failed; queued snapshot retained")
                }
            } else {
                transferGroups[pending.groupID] = group
            }
        }
    }
}

private struct PendingTransfer {
    let temporaryURL: URL
    let groupID: UUID
}

private struct TransferGroup {
    var remaining: Int
    var failures: [String]
    let completion: (String) -> Void
}
