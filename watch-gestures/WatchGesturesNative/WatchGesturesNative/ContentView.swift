import SwiftUI

struct ContentView: View {
    @EnvironmentObject private var receiver: PhoneTransferReceiver
    @StateObject private var externalRecorder = ExternalMicRecorder()

    var body: some View {
        NavigationStack {
            List {
                Section("10 cm output test") {
                    Picker("Watch mode", selection: $externalRecorder.selectedCondition) {
                        ForEach(ExternalCaptureCondition.allCases) { condition in
                            Text(condition.displayName).tag(condition)
                        }
                    }
                    .pickerStyle(.segmented)
                    .disabled(externalRecorder.isRecording)

                    Button {
                        externalRecorder.toggleRecording()
                    } label: {
                        Label(
                            externalRecorder.isRecording ? "Stop recording" : "Record iPhone mic",
                            systemImage: externalRecorder.isRecording ? "stop.fill" : "record.circle"
                        )
                    }
                    .tint(externalRecorder.isRecording ? .red : .accentColor)

                    Text(externalRecorder.status)
                        .font(.footnote)
                        .foregroundStyle(.secondary)

                    ForEach(externalRecorder.recordedFiles.prefix(4), id: \.self) { url in
                        HStack {
                            Text(url.lastPathComponent)
                                .font(.caption.monospaced())
                                .lineLimit(2)
                            Spacer()
                            ShareLink(item: url) {
                                Image(systemName: "square.and.arrow.up")
                            }
                            .accessibilityLabel("Share \(url.lastPathComponent)")
                        }
                    }
                }

                Section("Received exports") {
                    if receiver.receivedFiles.isEmpty {
                        Text("Export from the watch to receive CSV and timing files here.")
                            .foregroundStyle(.secondary)
                    } else {
                        ForEach(receiver.receivedFiles, id: \.self) { url in
                            HStack(spacing: 12) {
                                VStack(alignment: .leading, spacing: 4) {
                                    Text(url.lastPathComponent)
                                        .font(.headline)
                                    Text(url.pathExtension.uppercased())
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                                Spacer()
                                ShareLink(item: url) {
                                    Image(systemName: "square.and.arrow.up")
                                }
                                .accessibilityLabel("Share \(url.lastPathComponent)")
                            }
                        }
                    }
                }

                Section("Status") {
                    Label(receiver.status, systemImage: receiver.isReachable ? "applewatch.radiowaves.left.and.right" : "applewatch")
                }
            }
            .navigationTitle("Watch Gestures")
            .toolbar {
                Button {
                    receiver.refreshReceivedFiles()
                } label: {
                    Label("Refresh", systemImage: "arrow.clockwise")
                }
            }
        }
    }
}
