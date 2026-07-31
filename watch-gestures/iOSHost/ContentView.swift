import SwiftUI

struct ContentView: View {
    @EnvironmentObject private var receiver: PhoneTransferReceiver

    var body: some View {
        NavigationStack {
            List {
                Section("Received CSV files") {
                    if receiver.receivedFiles.isEmpty {
                        Text("Export from the watch to receive trial CSVs here.")
                            .foregroundStyle(.secondary)
                    } else {
                        ForEach(receiver.receivedFiles, id: \.self) { url in
                            VStack(alignment: .leading, spacing: 4) {
                                Text(url.lastPathComponent)
                                    .font(.headline)
                                Text(url.path)
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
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
