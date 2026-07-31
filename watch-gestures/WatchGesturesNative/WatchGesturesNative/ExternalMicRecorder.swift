import AVFAudio
import Combine
import Foundation

enum ExternalCaptureCondition: String, CaseIterable, Identifiable {
    case measurement
    case standard = "default"

    var id: String { rawValue }
    var displayName: String { rawValue.capitalized }
}

@MainActor
final class ExternalMicRecorder: NSObject, ObservableObject {
    @Published var selectedCondition: ExternalCaptureCondition = .measurement
    @Published private(set) var isRecording = false
    @Published private(set) var status = "Ready for a 10 cm recording"
    @Published private(set) var recordedFiles: [URL] = []

    private var recorder: AVAudioRecorder?
    private let recordingDirectory: URL

    override init() {
        recordingDirectory = FileManager.default.urls(
            for: .documentDirectory,
            in: .userDomainMask
        )[0].appendingPathComponent("ExternalMicRecordings", isDirectory: true)
        super.init()
        try? FileManager.default.createDirectory(
            at: recordingDirectory,
            withIntermediateDirectories: true
        )
        refresh()
    }

    func toggleRecording() {
        if isRecording {
            stopRecording()
        } else {
            Task { await startRecording() }
        }
    }

    func refresh() {
        let files = (try? FileManager.default.contentsOfDirectory(
            at: recordingDirectory,
            includingPropertiesForKeys: [.contentModificationDateKey],
            options: [.skipsHiddenFiles]
        )) ?? []
        recordedFiles = files
            .filter { $0.pathExtension.lowercased() == "wav" }
            .sorted { lhs, rhs in
                let left = (try? lhs.resourceValues(
                    forKeys: [.contentModificationDateKey]
                ).contentModificationDate) ?? .distantPast
                let right = (try? rhs.resourceValues(
                    forKeys: [.contentModificationDateKey]
                ).contentModificationDate) ?? .distantPast
                return left > right
            }
    }

    private func startRecording() async {
        guard !isRecording else { return }
        status = "Requesting microphone access..."
        guard await requestPermission() else {
            status = "Microphone permission denied"
            return
        }

        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.record, mode: .measurement, options: [])
            try session.setActive(true)

            let filename = "external_10cm_\(selectedCondition.rawValue)_\(Self.timestamp()).wav"
            let url = recordingDirectory.appendingPathComponent(filename)
            let settings: [String: Any] = [
                AVFormatIDKey: kAudioFormatLinearPCM,
                AVSampleRateKey: 48_000.0,
                AVNumberOfChannelsKey: 1,
                AVLinearPCMBitDepthKey: 32,
                AVLinearPCMIsFloatKey: true,
                AVLinearPCMIsBigEndianKey: false,
            ]
            let recorder = try AVAudioRecorder(url: url, settings: settings)
            guard recorder.prepareToRecord(), recorder.record() else {
                throw ExternalMicRecorderError.couldNotStart
            }
            self.recorder = recorder
            isRecording = true
            status = "Recording \(selectedCondition.displayName) Watch run"
        } catch {
            status = "Recording failed: \(error.localizedDescription)"
            try? AVAudioSession.sharedInstance().setActive(false)
        }
    }

    private func stopRecording() {
        guard isRecording else { return }
        recorder?.stop()
        recorder = nil
        isRecording = false
        try? AVAudioSession.sharedInstance().setActive(false)
        refresh()
        status = recordedFiles.first.map { "Saved \($0.lastPathComponent)" }
            ?? "Recording saved"
    }

    private func requestPermission() async -> Bool {
        await withCheckedContinuation { continuation in
            AVAudioApplication.requestRecordPermission { granted in
                continuation.resume(returning: granted)
            }
        }
    }

    private static func timestamp() -> String {
        ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "-")
    }
}

private enum ExternalMicRecorderError: LocalizedError {
    case couldNotStart

    var errorDescription: String? {
        "The iPhone microphone recorder could not start"
    }
}
