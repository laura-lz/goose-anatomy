import Foundation
import Combine
import WatchConnectivity

@MainActor
final class PhoneTransferReceiver: NSObject, ObservableObject {
    @Published var receivedFiles: [URL] = []
    @Published var status = "Waiting for watch export"
    @Published var isReachable = false

    private let session: WCSession? = WCSession.isSupported() ? .default : nil
    private let receivedDirectory: URL

    override init() {
        receivedDirectory = Self.makeReceivedDirectory()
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
            .filter { ["csv", "jsonl", "json", "wav"].contains($0.pathExtension.lowercased()) }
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
        let receivedDirectory = Self.makeReceivedDirectory()
        let destination = receivedDirectory.appendingPathComponent(file.fileURL.lastPathComponent)
        let result: Result<String, Error>

        do {
            try FileManager.default.createDirectory(at: receivedDirectory, withIntermediateDirectories: true)
            try? FileManager.default.removeItem(at: destination)
            try FileManager.default.moveItem(at: file.fileURL, to: destination)
            result = .success("Received \(destination.lastPathComponent)")
        } catch {
            result = .failure(error)
        }

        Task { @MainActor in
            switch result {
            case .success(let message):
                status = message
                refreshReceivedFiles()
            case .failure(let error):
                status = "Receive failed: \(error.localizedDescription)"
            }
        }
    }

    private nonisolated static func makeReceivedDirectory() -> URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("WatchGestureCSVs", isDirectory: true)
    }
}
