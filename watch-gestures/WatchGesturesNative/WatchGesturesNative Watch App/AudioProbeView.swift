import SwiftUI

struct AudioProbeView: View {
    @EnvironmentObject private var audioProbe: AudioProbeRunner

    var body: some View {
        ScrollView {
            VStack(spacing: 10) {
                Picker("Stage", selection: $audioProbe.selectedStage) {
                    ForEach(AudioGateStage.allCases) { stage in
                        Text(stage.displayName).tag(stage)
                    }
                }
                .disabled(audioProbe.isRunning)

                if audioProbe.selectedStage == .outputLevel {
                    Picker("Session", selection: $audioProbe.sessionMode) {
                        ForEach(ProbeAudioSessionMode.allCases) { mode in
                            Text(mode.displayName).tag(mode)
                        }
                    }
                    .disabled(audioProbe.isRunning)

                    Picker("Band", selection: $audioProbe.bandMode) {
                        ForEach(AudioBandMode.allCases) { mode in
                            Text(mode.displayName).tag(mode)
                        }
                    }
                    .disabled(audioProbe.isRunning)

                    Picker("Amplitude", selection: $audioProbe.chirpDriveLevel) {
                        ForEach(ChirpDriveLevel.allCases) { level in
                            Text(level.displayName).tag(level)
                        }
                    }
                    .disabled(audioProbe.isRunning)

                    Text("Phone mic 10 cm  •  10 s")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                }

                if audioProbe.selectedStage == .outward
                    || audioProbe.selectedStage == .inward
                    || audioProbe.selectedStage == .cadence
                    || audioProbe.selectedStage == .perFinger
                    || audioProbe.selectedStage == .interleavedFinger
                    || audioProbe.selectedStage == .rangeCalibration {
                    Picker("Wrist", selection: $audioProbe.physicalWristSide) {
                        ForEach(PhysicalWristSide.allCases) { side in
                            Text(side.displayName).tag(side)
                        }
                    }
                    .disabled(audioProbe.isRunning)

                    Picker("Crown", selection: $audioProbe.physicalCrownSide) {
                        ForEach(PhysicalCrownSide.allCases) { side in
                            Text(side.displayName).tag(side)
                        }
                    }
                    .disabled(audioProbe.isRunning)

                    Picker("Mount", selection: $audioProbe.wristMountSide) {
                        ForEach(WristMountSide.allCases) { side in
                            Text(side.displayName).tag(side)
                        }
                    }
                    .disabled(audioProbe.isRunning)

                    if audioProbe.selectedStage == .cadence {
                        Picker("Condition", selection: $audioProbe.cadenceCondition) {
                            ForEach(CadenceCondition.allCases) { condition in
                                Text(condition.displayName).tag(condition)
                            }
                        }
                        .disabled(audioProbe.isRunning)

                        Text("18-21 kHz  •  0.45  •  45 s")
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                    } else if audioProbe.selectedStage == .perFinger {
                        Picker("Block", selection: $audioProbe.perFingerCondition) {
                            ForEach(PerFingerCondition.allCases) { condition in
                                Text(condition.displayName).tag(condition)
                            }
                        }
                        .disabled(audioProbe.isRunning)

                        Text("18-21 kHz  •  0.45  •  90 s  •  80 fps")
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                    } else if audioProbe.selectedStage == .interleavedFinger {
                        Picker("Round", selection: $audioProbe.interleavedFingerRound) {
                            ForEach(InterleavedFingerRound.allCases) { round in
                                Text(round.displayName).tag(round)
                            }
                        }
                        .disabled(audioProbe.isRunning)

                        Text("18 trials  •  72 s  •  relax/flex/relax")
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                    } else if audioProbe.selectedStage == .rangeCalibration {
                        Picker("Target", selection: $audioProbe.rangeCalibrationDistance) {
                            ForEach(RangeCalibrationDistance.allCases) { distance in
                                Text(distance.displayName).tag(distance)
                            }
                        }
                        .disabled(audioProbe.isRunning)

                        Text("18-21 kHz  •  0.45  •  12 s  •  guarded 40 fps")
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                    } else {
                        Picker("Band", selection: $audioProbe.bandMode) {
                            ForEach(AudioBandMode.allCases) { mode in
                                Text(mode.displayName).tag(mode)
                            }
                        }
                        .disabled(audioProbe.isRunning)

                        Picker("Amplitude", selection: $audioProbe.chirpDriveLevel) {
                            ForEach(ChirpDriveLevel.allCases) { level in
                                Text(level.displayName).tag(level)
                            }
                        }
                        .disabled(audioProbe.isRunning)
                    }

                    Picker("Strap", selection: $audioProbe.strapTension) {
                        ForEach(StrapTension.allCases) { tension in
                            Text(tension.displayName).tag(tension)
                        }
                    }
                    .disabled(audioProbe.isRunning)

                    Picker("Posture", selection: $audioProbe.armPosture) {
                        ForEach(AcousticArmPosture.allCases) { posture in
                            Text(posture.displayName).tag(posture)
                        }
                    }
                    .disabled(audioProbe.isRunning)

                    Text("Watch setting: \(audioProbe.deviceGeometryLabel)")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }

                Button {
                    if audioProbe.isRunning {
                        audioProbe.cancel()
                    } else {
                        audioProbe.run()
                    }
                } label: {
                    if audioProbe.isRunning {
                        Label("Stop audio", systemImage: "stop.fill")
                            .frame(maxWidth: .infinity, minHeight: 48)
                    } else {
                        Label(runTitle, systemImage: "waveform")
                            .frame(maxWidth: .infinity, minHeight: 48)
                    }
                }
                .buttonStyle(.borderedProminent)
                .tint(audioProbe.isRunning ? .red : .accentColor)

                if audioProbe.isRunning
                    && (audioProbe.selectedStage == .outward
                        || audioProbe.selectedStage == .cadence
                        || audioProbe.selectedStage == .perFinger
                        || audioProbe.selectedStage == .interleavedFinger
                        || audioProbe.selectedStage == .rangeCalibration) {
                    Text(audioProbe.status)
                        .font(.title3.bold())
                        .frame(maxWidth: .infinity, minHeight: 38)
                        .multilineTextAlignment(.center)
                }

                if audioProbe.selectedStage != .capability {
                    DifferentialProfileView(values: audioProbe.differentialProfile)
                        .frame(height: 54)
                        .accessibilityLabel("Live differential echo profile")

                    VStack(spacing: 4) {
                        metric("Peak", "\(audioProbe.peakBin)")
                        metric("Magnitude", String(format: "%.4f", audioProbe.peakMagnitude))
                        metric("SNR", String(format: "%.1f dB", audioProbe.snrDB))
                        metric("Media volume", String(format: "%.0f%%", audioProbe.systemOutputVolume * 100))
                        metric("Session", compactMode(audioProbe.grantedMode))
                        metric("Jitter", String(format: "%.1f bins", audioProbe.jitterBins))
                        metric("2 s stability", String(format: "%+.1f dB", audioProbe.peakTrendDB))
                        metric("Motion", String(format: "%.4f", audioProbe.differentialEnergy))
                    }
                    .font(.caption.monospacedDigit())
                } else if audioProbe.actualSampleRate > 0 {
                    VStack(spacing: 4) {
                        metric("Input", String(format: "%.0f Hz", audioProbe.actualSampleRate))
                        metric("Output", String(format: "%.0f Hz", audioProbe.outputSampleRate))
                        metric("Active mode", compactMode(audioProbe.grantedMode))
                        metric("Advertised", audioProbe.measurementAvailable ? "yes" : "no")
                    }
                    .font(.caption.monospacedDigit())
                }

                Button {
                    audioProbe.export()
                } label: {
                    if audioProbe.isExporting {
                        ProgressView()
                            .frame(maxWidth: .infinity, minHeight: 42)
                    } else if audioProbe.hasExportedResults {
                        Label("Exported", systemImage: "checkmark.circle.fill")
                            .frame(maxWidth: .infinity, minHeight: 42)
                    } else {
                        Label("Export result", systemImage: "square.and.arrow.up")
                            .frame(maxWidth: .infinity, minHeight: 42)
                    }
                }
                .disabled(
                    audioProbe.isRunning
                    || audioProbe.isExporting
                    || audioProbe.hasExportedResults
                    || !audioProbe.hasResults
                )

                if !audioProbe.isRunning || audioProbe.selectedStage != .outward {
                    Text(audioProbe.status)
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                }
            }
            .padding(.horizontal, 8)
        }
        .navigationTitle("Gate 1")
    }

    private var runTitle: String {
        switch audioProbe.selectedStage {
        case .capability: "Check capability"
        case .audible: "Run audible gate"
        case .outputLevel: "Run output A/B"
        case .outward: "Run outward gate"
        case .inward: "Run inward gate"
        case .cadence: "Run cadence gate"
        case .perFinger: "Run per-finger block"
        case .interleavedFinger: "Run interleaved round"
        case .rangeCalibration: "Record range target"
        }
    }

    private func metric(_ title: String, _ value: String) -> some View {
        HStack {
            Text(title)
            Spacer()
            Text(value)
        }
    }

    private func compactMode(_ mode: String) -> String {
        mode.replacingOccurrences(of: "AVAudioSessionMode", with: "")
    }
}

private struct DifferentialProfileView: View {
    let values: [Double]

    var body: some View {
        GeometryReader { geometry in
            let peak = max(values.map(abs).max() ?? 0, 1e-9)
            Path { path in
                for index in values.indices {
                    let x = geometry.size.width * Double(index) / Double(max(1, values.count - 1))
                    let normalized = max(-1, min(1, values[index] / peak))
                    let y = geometry.size.height * (0.5 - 0.45 * normalized)
                    if index == values.startIndex {
                        path.move(to: CGPoint(x: x, y: y))
                    } else {
                        path.addLine(to: CGPoint(x: x, y: y))
                    }
                }
            }
            .stroke(.cyan, lineWidth: 1.5)

            Path { path in
                path.move(to: CGPoint(x: 0, y: geometry.size.height / 2))
                path.addLine(to: CGPoint(x: geometry.size.width, y: geometry.size.height / 2))
            }
            .stroke(.secondary.opacity(0.4), lineWidth: 0.5)
        }
    }
}
