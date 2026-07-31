import Foundation
import WatchConnectivity

@MainActor
final class PhoneTransferReceiver: NSObject, ObservableObject {
    @Published var receivedFiles: [URL] = []
    @Published var status = "Waiting for watch export"
    @Published var isReachable = false

    private let session: WCSession? = WCSession.isSupported() ? .default : nil
    private let receivedDirectory: URL

    override init() {
        let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        receivedDirectory = documents.appendingPathComponent("WatchGestureCSVs", isDirectory: true)
        super.init()

        try? FileManager.default.createDirectory(at: receivedDirectory, withIntermediateDirectories: true)
        refreshReceivedFiles()

        session?.delegate = self
        session?.activate()
    }

    func refreshReceivedFiles() {
        let files = (try? FileManager.default.contentsOfDirectory(
            at: receivedDirectory,
            includingPropertiesForKeys: [.contentModificationDateKey],
            options: [.skipsHiddenFiles]
        )) ?? []

        receivedFiles = files
            .filter { $0.pathExtension.lowercased() == "csv" }
            .sorted { lhs, rhs in
                let lDate = (try? lhs.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
                let rDate = (try? rhs.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
                return lDate > rDate
            }
    }
}

extension PhoneTransferReceiver: WCSessionDelegate {
    nonisolated func session(_ session: WCSession, activationDidCompleteWith activationState: WCSessionActivationState, error: Error?) {
        Task { @MainActor in
            if let error {
                status = "Activation failed: \(error.localizedDescription)"
            } else {
                status = "WatchConnectivity active"
            }
            isReachable = session.isReachable
        }
    }

    nonisolated func sessionDidBecomeInactive(_ session: WCSession) {}

    nonisolated func sessionDidDeactivate(_ session: WCSession) {
        session.activate()
    }

    nonisolated func sessionReachabilityDidChange(_ session: WCSession) {
        Task { @MainActor in
            isReachable = session.isReachable
        }
    }

    nonisolated func session(_ session: WCSession, didReceive file: WCSessionFile) {
        Task { @MainActor in
            let destination = receivedDirectory.appendingPathComponent(file.fileURL.lastPathComponent)
            try? FileManager.default.removeItem(at: destination)

            do {
                try FileManager.default.moveItem(at: file.fileURL, to: destination)
                status = "Received \(destination.lastPathComponent)"
                refreshReceivedFiles()
            } catch {
                status = "Receive failed: \(error.localizedDescription)"
            }
        }
    }
}
