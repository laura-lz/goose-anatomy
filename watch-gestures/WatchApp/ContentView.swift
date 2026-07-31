import SwiftUI

struct ContentView: View {
    @EnvironmentObject private var recorder: MotionRecorder

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                Picker("Finger", selection: $recorder.selectedLabel) {
                    ForEach(FingerLabel.allCases) { label in
                        Text(label.displayName).tag(label)
                    }
                }
                .pickerStyle(.wheel)
                .disabled(recorder.isRecording)

                Button {
                    if recorder.isRecording {
                        recorder.stopTrial()
                    } else {
                        recorder.startTrial()
                    }
                } label: {
                    Label(recorder.isRecording ? "Stop" : "Record", systemImage: recorder.isRecording ? "stop.fill" : "record.circle")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .tint(recorder.isRecording ? .red : .green)

                Button {
                    recorder.exportCSV()
                } label: {
                    Label("Export CSV", systemImage: "square.and.arrow.up")
                        .frame(maxWidth: .infinity)
                }
                .disabled(recorder.isRecording || recorder.sampleCount == 0)

                VStack(alignment: .leading, spacing: 6) {
                    statRow("Trials", "\(recorder.completedTrials)")
                    statRow("Rows", "\(recorder.sampleCount)")
                    statRow("Rate", String(format: "%.1f Hz", recorder.measuredSampleRate))
                    statRow("Trial", recorder.currentTrialDescription)
                }
                .font(.footnote.monospacedDigit())

                Text(recorder.status)
                    .font(.footnote)
                    .foregroundStyle(.secondary)

                Divider()

                Text("Protocol: forearm resting on a table; move only the finger. Pick finger, Record, flex/hold about 0.5 s, Stop. Collect 25+ trials per finger plus baseline; re-don the watch between some blocks.")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
            .padding()
        }
        .task {
            await recorder.prepare()
        }
    }

    private func statRow(_ title: String, _ value: String) -> some View {
        HStack {
            Text(title)
            Spacer()
            Text(value)
        }
    }
}
