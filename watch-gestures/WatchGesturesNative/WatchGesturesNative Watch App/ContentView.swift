import SwiftUI

struct ContentView: View {
    @EnvironmentObject private var recorder: MotionRecorder
    @EnvironmentObject private var audioProbe: AudioProbeRunner

    var body: some View {
        ScrollView {
            VStack(spacing: 10) {
                HStack(spacing: 8) {
                    VStack(alignment: .leading, spacing: 1) {
                        Text(recorder.trialPurpose.displayName)
                            .font(.headline)
                            .lineLimit(1)
                        Text("Trial #\(recorder.nextTrialID)")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer(minLength: 4)
                    NavigationLink {
                        CaptureSetupView()
                            .environmentObject(recorder)
                            .environmentObject(audioProbe)
                    } label: {
                        Image(systemName: "gearshape.fill")
                            .font(.title3)
                            .frame(width: 40, height: 40)
                    }
                    .buttonStyle(.bordered)
                    .accessibilityLabel("Capture setup")
                    .disabled(isBusy)
                }

                selectionControl

                Button {
                    if recorder.isRecording {
                        recorder.stopTrial()
                    } else {
                        recorder.startTrial()
                    }
                } label: {
                    if recorder.isStarting || recorder.isStopping {
                        ProgressView()
                            .frame(maxWidth: .infinity, minHeight: 54)
                    } else {
                        Label(recordButtonTitle, systemImage: recordButtonIcon)
                            .font(.headline)
                            .frame(maxWidth: .infinity, minHeight: 54)
                    }
                }
                .disabled(
                    recorder.isStarting
                    || recorder.isStopping
                    || recorder.isHapticProbeRunning
                    || recorder.isSpeakerProbeRunning
                )
                .buttonStyle(.borderedProminent)
                .tint(recorder.isRecording ? .red : .green)

                if recorder.trialPurpose == .myotonometry && recorder.isRecording {
                    Button {
                        if recorder.isHapticProbeRunning {
                            recorder.cancelHapticProbe()
                        } else {
                            recorder.runHapticProbe()
                        }
                    } label: {
                        Label(
                            recorder.isHapticProbeRunning ? "Stop impulses" : "Run 20 impulses",
                            systemImage: recorder.isHapticProbeRunning ? "stop.fill" : "waveform.path"
                        )
                        .frame(maxWidth: .infinity, minHeight: 44)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(recorder.isHapticProbeRunning ? .red : .accentColor)
                } else if usesSpeakerSequence {
                    Button {
                        if recorder.isSpeakerProbeRunning {
                            recorder.cancelSpeakerProbe()
                        } else {
                            recorder.runSpeakerProbe()
                        }
                    } label: {
                        if recorder.isSpeakerProbeRunning {
                            Label("Stop tones", systemImage: "stop.fill")
                                .frame(maxWidth: .infinity, minHeight: 44)
                        } else {
                            Label(speakerButtonTitle, systemImage: "speaker.wave.2.fill")
                                .frame(maxWidth: .infinity, minHeight: 44)
                        }
                    }
                    .disabled(!recorder.isRecording)
                    .buttonStyle(.borderedProminent)
                    .tint(recorder.isSpeakerProbeRunning ? .red : .accentColor)
                } else if !isPhase2Purpose && recorder.isRecording {
                    Button {
                        recorder.runHapticProbe()
                    } label: {
                        Label("Haptic sweep", systemImage: "waveform.path")
                            .frame(maxWidth: .infinity, minHeight: 44)
                    }
                    .disabled(recorder.isHapticProbeRunning)
                }

                Button {
                    recorder.exportCSV()
                } label: {
                    if recorder.isExporting {
                        ProgressView()
                            .frame(maxWidth: .infinity, minHeight: 42)
                    } else {
                        Label("Export data", systemImage: "square.and.arrow.up")
                            .frame(maxWidth: .infinity, minHeight: 42)
                    }
                }
                .disabled(isBusy || recorder.isExporting || recorder.completedTrials == 0)
                .buttonStyle(.bordered)

                Text(recorder.status)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .lineLimit(3)
                    .frame(maxWidth: .infinity)

                HStack {
                    Label("\(recorder.completedTrials)", systemImage: "checkmark.circle")
                    Spacer()
                    Text(String(format: "%.1f Hz", recorder.measuredSampleRate))
                        .monospacedDigit()
                }
                .font(.caption)
                .foregroundStyle(.secondary)

                Text(protocolFooter)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
            }
            .padding(.horizontal, 8)
            .padding(.bottom, 8)
        }
        .task {
            await recorder.prepare()
        }
    }

    @ViewBuilder
    private var selectionControl: some View {
        if recorder.trialPurpose == .passiveMMG {
            if recorder.mmgProtocolMode == .subjectivePilot {
                NavigationLink {
                    MMGEffortPickerView()
                        .environmentObject(recorder)
                } label: {
                    selectorLabel(
                        title: "Effort",
                        value: recorder.mmgEffortLevel.displayName,
                        icon: effortIcon
                    )
                }
                .buttonStyle(.borderedProminent)
                .tint(effortColor)
                .disabled(isBusy)
            } else {
                NavigationLink {
                    MMGForcePickerView()
                        .environmentObject(recorder)
                } label: {
                    selectorLabel(
                        title: "Force",
                        value: recorder.mmgForceLevel.displayName,
                        icon: "gauge.with.dots.needle.50percent"
                    )
                }
                .buttonStyle(.borderedProminent)
                .disabled(isBusy)
            }
        } else if recorder.trialPurpose == .speakerProbe {
            selectorLabel(title: "Sequence", value: "20-300 Hz", icon: "speaker.wave.2.fill")
                .foregroundStyle(.secondary)
        } else if recorder.trialPurpose == .aliasProbe {
            selectorLabel(title: "Sequence", value: "0.9-3.5 kHz", icon: "waveform.badge.magnifyingglass")
                .foregroundStyle(.secondary)
        } else if recorder.trialPurpose == .strapProbe {
            NavigationLink {
                StrapPickerView()
                    .environmentObject(recorder)
            } label: {
                selectorLabel(
                    title: "Strap",
                    value: recorder.strapTension.displayName,
                    icon: "watch.analog"
                )
            }
            .buttonStyle(.borderedProminent)
            .disabled(isBusy)
        } else if recorder.trialPurpose == .passiveBioacoustic {
            NavigationLink {
                BioacousticEventPickerView()
                    .environmentObject(recorder)
            } label: {
                selectorLabel(
                    title: "Event",
                    value: recorder.bioacousticEventClass.displayName,
                    icon: "waveform.path.ecg"
                )
            }
            .buttonStyle(.borderedProminent)
            .disabled(isBusy)
        } else if recorder.trialPurpose == .myotonometry {
            NavigationLink {
                HapticPickerView()
                    .environmentObject(recorder)
            } label: {
                selectorLabel(
                    title: "Haptic",
                    value: recorder.selectedHaptic.displayName,
                    icon: "waveform.path"
                )
            }
            .buttonStyle(.borderedProminent)
            .disabled(isBusy)
        } else {
            NavigationLink {
                FingerPickerView()
                    .environmentObject(recorder)
            } label: {
                selectorLabel(
                    title: "Finger",
                    value: recorder.selectedLabel.displayName,
                    icon: "hand.point.up.left.fill"
                )
            }
            .buttonStyle(.borderedProminent)
            .disabled(isBusy || recorder.isSyncTrial)
        }
    }

    private func selectorLabel(title: String, value: String, icon: String) -> some View {
        HStack(spacing: 10) {
            Image(systemName: icon)
                .font(.title3)
            VStack(alignment: .leading, spacing: 1) {
                Text(title)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Text(value)
                    .font(.headline)
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
            }
            Spacer(minLength: 2)
            Image(systemName: "chevron.up.chevron.down")
                .font(.caption)
        }
        .frame(maxWidth: .infinity, minHeight: 48)
    }

    private var effortIcon: String {
        switch recorder.mmgEffortLevel {
        case .relaxed: "hand.raised.fill"
        case .regular: "waveform.path"
        case .firm: "bolt.fill"
        }
    }

    private var effortColor: Color {
        switch recorder.mmgEffortLevel {
        case .relaxed: .blue
        case .regular: .green
        case .firm: .orange
        }
    }

    private var isBusy: Bool {
        recorder.isRecording || recorder.isStarting || recorder.isStopping
    }

    private var isPhase2Purpose: Bool {
        switch recorder.trialPurpose {
        case .passiveMMG, .speakerProbe, .aliasProbe, .passiveBioacoustic, .strapProbe, .myotonometry:
            true
        default:
            false
        }
    }

    private var protocolFooter: String {
        switch recorder.trialPurpose {
        case .passiveMMG:
            recorder.mmgProtocolMode == .subjectivePilot
                ? "Same posture | steady 8 s | rest 15 s"
                : "Steady 8 s | rest 20 s"
        case .speakerProbe:
            "Remain still until the tone sequence finishes"
        case .aliasProbe:
            "Remain still until the alias sequence finishes"
        case .passiveBioacoustic:
            "Repeat only the selected event for 8 s"
        case .strapProbe:
            "Hand fully relaxed | do not re-don mid-block"
        case .myotonometry:
            "Tight strap | arm supported | hand fully relaxed"
        default:
            "Keep the forearm supported and wrist still"
        }
    }

    private var recordButtonTitle: String {
        recorder.isRecording ? "Stop" : "Record"
    }

    private var recordButtonIcon: String {
        recorder.isRecording ? "stop.fill" : "record.circle"
    }

    private var usesSpeakerSequence: Bool {
        recorder.trialPurpose == .speakerProbe
            || recorder.trialPurpose == .aliasProbe
            || recorder.trialPurpose == .strapProbe
    }

    private var speakerButtonTitle: String {
        switch recorder.trialPurpose {
        case .aliasProbe: "Run alias tones"
        case .strapProbe: "Run strap sweep"
        default: "Run tones"
        }
    }
}

private struct MMGEffortPickerView: View {
    @EnvironmentObject private var recorder: MotionRecorder
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        List(MMGEffortLevel.allCases) { level in
            Button {
                recorder.mmgEffortLevel = level
                dismiss()
            } label: {
                HStack {
                    Text(level.displayName)
                        .font(.headline)
                    Spacer()
                    if recorder.mmgEffortLevel == level {
                        Image(systemName: "checkmark")
                            .foregroundStyle(.green)
                    }
                }
                .frame(minHeight: 38)
            }
        }
        .navigationTitle("Effort")
    }
}

private struct MMGForcePickerView: View {
    @EnvironmentObject private var recorder: MotionRecorder
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        List(MMGForceLevel.allCases) { level in
            Button {
                recorder.mmgForceLevel = level
                dismiss()
            } label: {
                HStack {
                    Text(level.displayName)
                    Spacer()
                    if recorder.mmgForceLevel == level {
                        Image(systemName: "checkmark")
                            .foregroundStyle(.green)
                    }
                }
                .frame(minHeight: 38)
            }
        }
        .navigationTitle("Force")
    }
}

private struct FingerPickerView: View {
    @EnvironmentObject private var recorder: MotionRecorder
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        List(FingerLabel.allCases) { label in
            Button {
                recorder.selectedLabel = label
                dismiss()
            } label: {
                HStack {
                    Text(label.displayName)
                    Spacer()
                    if recorder.selectedLabel == label {
                        Image(systemName: "checkmark")
                            .foregroundStyle(.green)
                    }
                }
                .frame(minHeight: 38)
            }
        }
        .navigationTitle("Finger")
    }
}

private struct BioacousticEventPickerView: View {
    @EnvironmentObject private var recorder: MotionRecorder
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        List(BioacousticEventClass.allCases) { eventClass in
            Button {
                recorder.bioacousticEventClass = eventClass
                dismiss()
            } label: {
                HStack {
                    Text(eventClass.displayName)
                    Spacer()
                    if recorder.bioacousticEventClass == eventClass {
                        Image(systemName: "checkmark")
                            .foregroundStyle(.green)
                    }
                }
                .frame(minHeight: 38)
            }
        }
        .navigationTitle("Event")
    }
}

private struct HapticPickerView: View {
    @EnvironmentObject private var recorder: MotionRecorder
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        List(recorder.trialPurpose == .myotonometry ? HapticProbeType.myotonometryCases : HapticProbeType.allCases) { haptic in
            Button {
                recorder.selectedHaptic = haptic
                dismiss()
            } label: {
                HStack {
                    Text(haptic.displayName)
                    Spacer()
                    if recorder.selectedHaptic == haptic {
                        Image(systemName: "checkmark")
                            .foregroundStyle(.green)
                    }
                }
                .frame(minHeight: 38)
            }
        }
        .navigationTitle("Haptic")
    }
}

private struct StrapPickerView: View {
    @EnvironmentObject private var recorder: MotionRecorder
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        List(StrapTension.allCases) { tension in
            Button {
                recorder.strapTension = tension
                dismiss()
            } label: {
                HStack {
                    Text(tension.displayName)
                    Spacer()
                    if recorder.strapTension == tension {
                        Image(systemName: "checkmark")
                            .foregroundStyle(.green)
                    }
                }
                .frame(minHeight: 38)
            }
        }
        .navigationTitle("Strap")
    }
}

private struct CaptureSetupView: View {
    @EnvironmentObject private var recorder: MotionRecorder
    @EnvironmentObject private var audioProbe: AudioProbeRunner

    var body: some View {
        List {
            Section("Experiment") {
                Picker("Purpose", selection: $recorder.trialPurpose) {
                    ForEach(TrialPurpose.allCases) { purpose in
                        Text(purpose.displayName).tag(purpose)
                    }
                }

                if recorder.trialPurpose == .passiveMMG {
                    Picker("Protocol", selection: $recorder.mmgProtocolMode) {
                        ForEach(MMGProtocolMode.allCases) { mode in
                            Text(mode.displayName).tag(mode)
                        }
                    }
                    Picker("Strap", selection: $recorder.strapTension) {
                        ForEach(StrapTension.allCases) { tension in
                            Text(tension.displayName).tag(tension)
                        }
                    }
                } else if recorder.trialPurpose == .myotonometry {
                    Picker("Strap", selection: $recorder.strapTension) {
                        ForEach(StrapTension.allCases) { tension in
                            Text(tension.displayName).tag(tension)
                        }
                    }
                    Picker("Haptic", selection: $recorder.selectedHaptic) {
                        ForEach(HapticProbeType.myotonometryCases) { haptic in
                            Text(haptic.displayName).tag(haptic)
                        }
                    }
                } else if recorder.trialPurpose == .speakerProbe
                    || recorder.trialPurpose == .aliasProbe
                    || recorder.trialPurpose == .passiveBioacoustic
                    || recorder.trialPurpose == .strapProbe {
                    Picker("Strap", selection: $recorder.strapTension) {
                        ForEach(StrapTension.allCases) { tension in
                            Text(tension.displayName).tag(tension)
                        }
                    }
                } else {
                    Picker("Capture", selection: $recorder.captureSource) {
                        ForEach(CaptureSource.allCases) { source in
                            Text(source.displayName).tag(source)
                        }
                    }
                    Toggle("Sync trial", isOn: $recorder.isSyncTrial)
                    Picker("Haptic", selection: $recorder.selectedHaptic) {
                        ForEach(HapticProbeType.allCases) { haptic in
                            Text(haptic.displayName).tag(haptic)
                        }
                    }
                }
            }

            Section("Tools") {
                NavigationLink {
                    AudioProbeView()
                        .environmentObject(audioProbe)
                } label: {
                    Label("Audio gate", systemImage: "waveform.badge.mic")
                }
            }

            Section("Diagnostics") {
                setupRow("Trials", "\(recorder.completedTrials)")
                setupRow("Rows", "\(recorder.sampleCount)")
                setupRow("Mode", recorder.captureMode)
                Text(recorder.capabilitySummary)
                    .font(.caption2.monospaced())
            }
        }
        .navigationTitle("Setup")
    }

    private func setupRow(_ title: String, _ value: String) -> some View {
        HStack {
            Text(title)
            Spacer()
            Text(value)
                .foregroundStyle(.secondary)
        }
    }
}
