import AVFAudio
import Combine
import Foundation
import WatchKit

enum WristMountSide: String, CaseIterable, Identifiable {
    case dorsal
    case volar

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .dorsal: "Dorsal (back)"
        case .volar: "Volar (palm)"
        }
    }
}

enum AudioBandMode: String, CaseIterable, Identifiable {
    case reference
    case wide

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .reference: "Reference"
        case .wide: "Wide 12-20.5"
        }
    }
}

enum ProbeAudioSessionMode: String, CaseIterable, Identifiable {
    case measurement
    case standard = "default"

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .measurement: "Measurement"
        case .standard: "Default"
        }
    }

    var avMode: AVAudioSession.Mode {
        switch self {
        case .measurement: .measurement
        case .standard: .default
        }
    }
}

enum ChirpDriveLevel: String, CaseIterable, Identifiable {
    case a018
    case a030
    case a045
    case a060
    case a080

    var id: String { rawValue }

    var amplitude: Double {
        switch self {
        case .a018: 0.18
        case .a030: 0.30
        case .a045: 0.45
        case .a060: 0.60
        case .a080: 0.80
        }
    }

    var displayName: String { String(format: "%.2f", amplitude) }
}

enum AcousticArmPosture: String, CaseIterable, Identifiable {
    case table
    case floating

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .table: "Forearm on table"
        case .floating: "Forearm floating"
        }
    }
}

enum CadenceCondition: String, CaseIterable, Identifiable {
    case still
    case hz070
    case hz100
    case hz130

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .still: "Still control"
        case .hz070: "0.7 Hz"
        case .hz100: "1.0 Hz"
        case .hz130: "1.3 Hz"
        }
    }

    var frequencyHz: Double? {
        switch self {
        case .still: nil
        case .hz070: 0.7
        case .hz100: 1.0
        case .hz130: 1.3
        }
    }
}

enum PerFingerCondition: String, CaseIterable, Identifiable {
    case stillStart = "still_start"
    case all
    case thumb
    case index
    case pinky
    case stillEnd = "still_end"

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .stillStart: "1. Still (start)"
        case .all: "2. All fingers"
        case .thumb: "3. Thumb only"
        case .index: "4. Index only"
        case .pinky: "5. Pinky only"
        case .stillEnd: "6. Still (end)"
        }
    }

    var isStill: Bool {
        self == .stillStart || self == .stillEnd
    }
}

enum InterleavedFingerRound: Int, CaseIterable, Identifiable {
    case round1 = 1
    case round2 = 2
    case round3 = 3
    case round4 = 4

    var id: Int { rawValue }
    var displayName: String { "Round \(rawValue) of 4" }
}

enum RangeCalibrationDistance: String, CaseIterable, Identifiable {
    case noBoard = "none"
    case cm05 = "05cm"
    case cm10 = "10cm"
    case cm15 = "15cm"
    case cm20 = "20cm"
    case cm30 = "30cm"

    var id: String { rawValue }

    var centimeters: Double? {
        switch self {
        case .noBoard: nil
        case .cm05: 5
        case .cm10: 10
        case .cm15: 15
        case .cm20: 20
        case .cm30: 30
        }
    }

    var displayName: String {
        centimeters.map { String(format: "%.0f cm board", $0) } ?? "No board baseline"
    }
}

enum PhysicalWristSide: String, CaseIterable, Identifiable {
    case left
    case right

    var id: String { rawValue }
    var displayName: String { rawValue.capitalized }
}

enum PhysicalCrownSide: String, CaseIterable, Identifiable {
    case left
    case right

    var id: String { rawValue }
    var displayName: String { rawValue.capitalized }
}

enum AudioGateStage: String, CaseIterable, Identifiable {
    case capability
    case audible
    case outputLevel = "output_level"
    case outward
    case inward
    case cadence
    case perFinger = "per_finger"
    case interleavedFinger = "interleaved_finger"
    case rangeCalibration = "range_calibration"

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .capability: "Capability"
        case .audible: "1-3 kHz"
        case .outputLevel: "Output A/B"
        case .outward: "Outward hand"
        case .inward: "Inward forearm"
        case .cadence: "Finger cadence"
        case .perFinger: "Per-finger test"
        case .interleavedFinger: "Interleaved fingers"
        case .rangeCalibration: "Range calibration"
        }
    }

    func frequencyBand(sampleRate: Double, mode: AudioBandMode) -> (start: Double, end: Double)? {
        switch self {
        case .capability: return nil
        case .audible: return (1_000, 3_000)
        case .outputLevel, .outward, .cadence, .perFinger, .interleavedFinger, .rangeCalibration:
            return mode == .wide
                ? (12_000, min(20_500, sampleRate * 0.465))
                : (18_000, 21_000)
        case .inward:
            if mode == .wide {
                return (12_000, min(20_500, sampleRate * 0.465))
            }
            if sampleRate >= 80_000 {
                return (20_000, 29_000)
            } else if sampleRate >= 47_000 {
                return (18_000, 23_000)
            } else {
                return (18_000, min(20_500, sampleRate * 0.47))
            }
        }
    }

    var orientation: String? {
        switch self {
        case .outward, .cadence, .perFinger, .interleavedFinger, .rangeCalibration: "distal_hand"
        case .inward: "proximal_forearm"
        default: nil
        }
    }

    var recommendedMountSide: WristMountSide? {
        switch self {
        case .outward, .cadence, .perFinger, .interleavedFinger, .rangeCalibration: .dorsal
        case .inward: .volar
        default: nil
        }
    }

    var activePrompt: String {
        switch self {
        case .capability: "Checking route"
        case .audible, .outward: "Move fingers near Watch"
        case .outputLevel: "Keep iPhone fixed at 10 cm"
        case .inward: "Grip and release"
        case .cadence, .perFinger, .interleavedFinger: "Follow the visual cue"
        case .rangeCalibration: "Hold board still"
        }
    }
}

@MainActor
final class AudioProbeRunner: ObservableObject {
    @Published var selectedStage: AudioGateStage = .capability {
        didSet {
            if let recommendedMountSide = selectedStage.recommendedMountSide {
                wristMountSide = recommendedMountSide
            }
            if selectedStage == .cadence || selectedStage == .perFinger
                || selectedStage == .interleavedFinger
                || selectedStage == .rangeCalibration {
                bandMode = .reference
                chirpDriveLevel = .a045
                armPosture = .table
            }
            if selectedStage == .outputLevel {
                bandMode = .reference
                chirpDriveLevel = .a045
            }
        }
    }
    @Published var wristMountSide: WristMountSide = .dorsal
    @Published var bandMode: AudioBandMode = .reference
    @Published var sessionMode: ProbeAudioSessionMode = .measurement
    @Published var chirpDriveLevel: ChirpDriveLevel = .a018
    @Published var strapTension: StrapTension = .medium
    @Published var armPosture: AcousticArmPosture = .table
    @Published var physicalWristSide: PhysicalWristSide = .left
    @Published var physicalCrownSide: PhysicalCrownSide = .right
    @Published var cadenceCondition: CadenceCondition = .still
    @Published var perFingerCondition: PerFingerCondition = .stillStart
    @Published var interleavedFingerRound: InterleavedFingerRound = .round1
    @Published var rangeCalibrationDistance: RangeCalibrationDistance = .noBoard
    @Published private(set) var detectedWristSide = "unknown"
    @Published private(set) var detectedCrownSide = "unknown"
    @Published private(set) var isRunning = false
    @Published private(set) var status = "Ready"
    @Published private(set) var actualSampleRate = 0.0
    @Published private(set) var outputSampleRate = 0.0
    @Published private(set) var systemOutputVolume = 0.0
    @Published private(set) var measurementAvailable = false
    @Published private(set) var grantedMode = "unknown"
    @Published private(set) var peakBin = 0
    @Published private(set) var peakMagnitude = 0.0
    @Published private(set) var snrDB = 0.0
    @Published private(set) var jitterBins = 0.0
    @Published private(set) var peakTrendDB = 0.0
    @Published private(set) var differentialEnergy = 0.0
    @Published private(set) var differentialProfile = [Double](repeating: 0, count: 60)
    @Published private(set) var hasResults = false
    @Published private(set) var isExporting = false
    @Published private(set) var hasExportedResults = false

    private let exporter = WatchConnectivityExporter()
    private var resultFiles: [URL] = []
    private var runTask: Task<Void, Never>?

    init() {
        exporter.activate()
        refreshDeviceGeometry()
        physicalWristSide = detectedWristSide == "right" ? .right : .left
        physicalCrownSide = detectedCrownSide == "left" ? .left : .right
    }

    var deviceGeometryLabel: String {
        "\(detectedWristSide.capitalized) wrist, crown \(detectedCrownSide)"
    }

    func run() {
        guard !isRunning else { return }
        refreshDeviceGeometry()
        isRunning = true
        hasResults = false
        isExporting = false
        hasExportedResults = false
        resultFiles = []
        resetReadout()
        status = "Requesting microphone access..."
        runTask = Task { [weak self] in
            guard let self else { return }
            do {
                guard await requestMicrophonePermission() else {
                    throw AudioProbeError.microphoneDenied
                }
                if selectedStage == .capability {
                    try runCapabilityProbe()
                } else {
                    try await runSignalProbe(stage: selectedStage)
                }
            } catch is CancellationError {
                status = "Audio gate cancelled"
            } catch {
                status = "Gate failed: \(error.localizedDescription)"
                saveFailure(error)
            }
            isRunning = false
            runTask = nil
        }
    }

    func cancel() {
        guard isRunning else { return }
        status = "Cancelling audio gate..."
        runTask?.cancel()
    }

    func export() {
        guard !isRunning, !isExporting, !hasExportedResults, !resultFiles.isEmpty else { return }
        isExporting = true
        exporter.transfer(files: resultFiles) { [weak self] message in
            Task { @MainActor in
                guard let self else { return }
                self.status = message
                if message.hasPrefix("Queued") {
                    return
                }
                self.isExporting = false
                self.hasExportedResults = message.hasPrefix("Delivered")
            }
        }
    }

    private func requestMicrophonePermission() async -> Bool {
        await withCheckedContinuation { continuation in
            AVAudioApplication.requestRecordPermission { granted in
                continuation.resume(returning: granted)
            }
        }
    }

    private func configureSession(
        requestedMode: ProbeAudioSessionMode = .measurement
    ) throws -> AudioSessionSnapshot {
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.playAndRecord, mode: requestedMode.avMode, options: [])
        try session.setActive(true)

        let availableModes = session.availableModes.map(\.rawValue)
        measurementAvailable = session.availableModes.contains(.measurement)
        grantedMode = session.mode.rawValue
        actualSampleRate = session.sampleRate
        systemOutputVolume = Double(session.outputVolume)
        return AudioSessionSnapshot(
            requestedMode: requestedMode.rawValue,
            requestedSampleRates: [96_000, 48_000],
            actualSessionSampleRate: session.sampleRate,
            category: session.category.rawValue,
            mode: session.mode.rawValue,
            availableModes: availableModes,
            measurementAvailable: measurementAvailable,
            inputLatency: session.inputLatency,
            outputLatency: session.outputLatency,
            ioBufferDuration: session.ioBufferDuration,
            outputRoute: session.currentRoute.outputs.map { $0.portName }.joined(separator: ","),
            outputVolume: session.outputVolume
        )
    }

    private func runCapabilityProbe() throws {
        status = "Opening full-duplex route..."
        let snapshot = try configureSession()
        let engine = AVAudioEngine()
        let inputRate = engine.inputNode.outputFormat(forBus: 0).sampleRate
        let outputRate = engine.mainMixerNode.outputFormat(forBus: 0).sampleRate
        actualSampleRate = inputRate
        outputSampleRate = outputRate
        try? AVAudioSession.sharedInstance().setActive(false)

        let metadata = metadataObject(
            stage: .capability,
            snapshot: snapshot,
            inputRate: inputRate,
            outputRate: outputRate,
            summary: nil
        )
        let url = documentsURL(
            filename: "audio_gate_capability_\(Self.timestamp())_metadata.json"
        )
        try writeJSON(metadata, to: url)
        resultFiles = [url]
        hasResults = true
        status = "Saved: \(Int(inputRate))/\(Int(outputRate)) Hz"
    }

    private func runSignalProbe(stage: AudioGateStage) async throws {
        status = "Opening full-duplex route..."
        let requestedMode = stage == .outputLevel ? sessionMode : .measurement
        let snapshot = try configureSession(requestedMode: requestedMode)
        let session = AVAudioSession.sharedInstance()
        let engine = AVAudioEngine()
        let player = AVAudioPlayerNode()
        engine.attach(player)

        let input = engine.inputNode
        let inputFormat = input.outputFormat(forBus: 0)
        let outputFormat = engine.mainMixerNode.outputFormat(forBus: 0)
        guard inputFormat.sampleRate > 0, outputFormat.sampleRate > 0 else {
            throw AudioProbeError.noAudioRoute
        }
        actualSampleRate = inputFormat.sampleRate
        outputSampleRate = outputFormat.sampleRate
        let usableRouteRate = min(inputFormat.sampleRate, outputFormat.sampleRate)
        guard let band = stage.frequencyBand(sampleRate: usableRouteRate, mode: bandMode) else {
            throw AudioProbeError.invalidStage
        }
        let startFrequency = band.start
        let endFrequency = band.end
        guard endFrequency < outputFormat.sampleRate / 2 else {
            throw AudioProbeError.bandExceedsNyquist
        }
        let usesWatchHandFrameClock = stage == .perFinger
            || stage == .interleavedFinger
            || stage == .rangeCalibration
        let playbackSourceRate = usesWatchHandFrameClock
            ? inputFormat.sampleRate
            : outputFormat.sampleRate
        guard
            let playbackFormat = AVAudioFormat(
                standardFormatWithSampleRate: playbackSourceRate,
                channels: 1
            ),
            let referenceFormat = AVAudioFormat(
                standardFormatWithSampleRate: inputFormat.sampleRate,
                channels: 1
            )
        else {
            throw AudioProbeError.noAudioRoute
        }
        engine.connect(player, to: engine.mainMixerNode, format: playbackFormat)
        player.volume = 1.0
        engine.mainMixerNode.outputVolume = 1.0

        // The bounded per-finger test uses a 600-sample, 80 fps source clock.
        // AVAudioEngine continuously converts that 48 kHz source to the Watch's
        // measured 44.1 kHz output route; the recorded reference stays at 48 kHz.
        let activeChirpDuration = usesWatchHandFrameClock
            ? 600.0 / inputFormat.sampleRate
            : 0.010
        let chirpDuration = stage == .rangeCalibration
            ? activeChirpDuration * 2
            : activeChirpDuration
        let captureDuration = switch stage {
        case .outputLevel: 10.0
        case .perFinger: 90.0
        case .interleavedFinger: 72.0
        case .cadence: 45.0
        case .rangeCalibration: 12.0
        default: 8.0
        }
        let playbackActiveChirp = Self.makeChirpSamples(
            sampleRate: playbackFormat.sampleRate,
            duration: activeChirpDuration,
            startFrequency: startFrequency,
            endFrequency: endFrequency,
            amplitude: chirpDriveLevel.amplitude,
            useCosineWindow: stage == .rangeCalibration
        )
        let inputActiveChirp = Self.makeChirpSamples(
            sampleRate: referenceFormat.sampleRate,
            duration: activeChirpDuration,
            startFrequency: startFrequency,
            endFrequency: endFrequency,
            amplitude: chirpDriveLevel.amplitude,
            useCosineWindow: stage == .rangeCalibration
        )
        let playbackChirp = stage == .rangeCalibration
            ? playbackActiveChirp + [Float](repeating: 0, count: playbackActiveChirp.count)
            : playbackActiveChirp
        let inputReference = stage == .rangeCalibration
            ? inputActiveChirp + [Float](repeating: 0, count: inputActiveChirp.count)
            : inputActiveChirp
        let playback = try Self.makeRepeatedBuffer(
            format: playbackFormat,
            chirp: playbackChirp,
            duration: captureDuration
        )
        let referenceBuffer = try Self.makeBuffer(format: referenceFormat, samples: inputReference)

        let cadenceStem: String
        switch stage {
        case .outputLevel:
            cadenceStem = "_\(sessionMode.rawValue)"
        case .cadence:
            cadenceStem = "_\(cadenceCondition.rawValue)"
        case .perFinger:
            cadenceStem = "_\(perFingerCondition.rawValue)"
        case .interleavedFinger:
            cadenceStem = "_round\(interleavedFingerRound.rawValue)"
        case .rangeCalibration:
            cadenceStem = "_\(rangeCalibrationDistance.rawValue)"
        default:
            cadenceStem = ""
        }
        let geometryStem = stage.orientation == nil
            ? ""
            : "_\(physicalWristSide.rawValue)-crown-\(physicalCrownSide.rawValue)_\(wristMountSide.rawValue)_\(bandMode.rawValue)_\(chirpDriveLevel.rawValue)"
        let stem = "audio_gate_\(stage.rawValue)\(cadenceStem)\(geometryStem)_\(Self.timestamp())"
        let inputURL = documentsURL(filename: "\(stem)_input.wav")
        let referenceURL = documentsURL(filename: "\(stem)_reference.wav")
        let framesURL = documentsURL(filename: "\(stem)_frames.csv")
        let metadataURL = documentsURL(filename: "\(stem)_metadata.json")
        let imuURL = documentsURL(filename: "\(stem)_imu.csv")
        let sink = try AudioFileSink(url: inputURL, settings: inputFormat.settings)
        let referenceFile = try AVAudioFile(forWriting: referenceURL, settings: referenceFormat.settings)
        try referenceFile.write(from: referenceBuffer)

        let centeredReference = Self.centered(inputReference)
        let twoSecondFrameCount = max(
            1,
            Int((2 * inputFormat.sampleRate / Double(inputReference.count)).rounded())
        )
        let processor = AcousticGateProcessor(
            reference: centeredReference,
            sampleRate: inputFormat.sampleRate
        ) { [weak self] metrics in
            guard let self else { return }
            peakBin = metrics.peakBin
            peakMagnitude = metrics.peakMagnitude
            snrDB = metrics.snrDB
            jitterBins = metrics.jitterBins
            if metrics.frameIndex < twoSecondFrameCount {
                peakTrendDB = metrics.peakTrendDB
            }
            differentialEnergy = metrics.differentialEnergy
            differentialProfile = metrics.differentialProfile
            if stage == .cadence {
                let elapsed = Double(metrics.frameIndex) * chirpDuration
                let remaining = max(0, Int(ceil(captureDuration - elapsed)))
                let condition = cadenceCondition.frequencyHz.map { String(format: "%.1f Hz", $0) }
                    ?? "STAY STILL"
                status = "\(condition)  \(remaining)s"
            } else if stage == .perFinger {
                let elapsed = Double(metrics.frameIndex) * chirpDuration
                let remaining = max(0, Int(ceil(captureDuration - elapsed)))
                let condition = perFingerCondition.isStill
                    ? "STAY STILL"
                    : perFingerCondition.displayName
                status = "\(condition)  \(remaining)s"
            } else if stage == .interleavedFinger {
                let elapsed = Double(metrics.frameIndex) * chirpDuration
                status = Self.interleavedFingerPrompt(
                    at: elapsed,
                    round: interleavedFingerRound
                )
            } else if stage == .rangeCalibration {
                let elapsed = Double(metrics.frameIndex) * chirpDuration
                let remaining = max(0, Int(ceil(captureDuration - elapsed)))
                status = "\(rangeCalibrationDistance.displayName)  \(remaining)s"
            } else if stage == .outward {
                let elapsed = Double(metrics.frameIndex) * chirpDuration
                status = Self.grossTargetPrompt(at: elapsed, mount: wristMountSide)
            } else if stage == .outputLevel {
                let elapsed = Double(metrics.frameIndex) * chirpDuration
                let remaining = max(0, Int(ceil(captureDuration - elapsed)))
                status = "\(sessionMode.displayName)  \(remaining)s"
            } else {
                status = metrics.frameIndex < twoSecondFrameCount
                    ? "Hold still for 2 s"
                    : stage.activePrompt
            }
        }

        input.installTap(onBus: 0, bufferSize: 1_024, format: inputFormat) { buffer, _ in
            sink.write(buffer)
            guard let channel = buffer.floatChannelData?[0] else { return }
            let samples = Array(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)))
            processor.append(samples)
        }

        do {
            engine.prepare()
            try engine.start()
            let motionCapture = (stage == .cadence || stage == .perFinger
                || stage == .interleavedFinger)
                ? CadenceMotionCapture()
                : nil
            motionCapture?.start()
            player.scheduleBuffer(playback, at: nil, options: [], completionHandler: nil)
            let playbackClockAnchor = ClockAnchor.capture()
            player.play()
            if stage == .cadence {
                status = cadenceCondition.frequencyHz.map { String(format: "%.1f Hz  45s", $0) }
                    ?? "STAY STILL  45s"
            } else if stage == .perFinger {
                status = perFingerCondition.isStill
                    ? "STAY STILL  90s"
                    : "\(perFingerCondition.displayName)  90s"
            } else if stage == .interleavedFinger {
                status = "RELAX  •  Round \(interleavedFingerRound.rawValue)"
            } else if stage == .rangeCalibration {
                status = "\(rangeCalibrationDistance.displayName)  12s"
            } else if stage == .outputLevel {
                status = "\(sessionMode.displayName)  10s"
            } else {
                status = stage == .outward ? "STRAIGHT" : "Hold still for 2 s"
            }
            do {
                try await Task.sleep(for: .seconds(captureDuration + 0.5))
            } catch {
                _ = await motionCapture?.stop()
                throw error
            }

            input.removeTap(onBus: 0)
            player.stop()
            engine.stop()
            let motionCSV = await motionCapture?.stop()
            let summary = processor.finish()
            let metadata = metadataObject(
                stage: stage,
                snapshot: snapshot,
                inputRate: inputFormat.sampleRate,
                outputRate: outputFormat.sampleRate,
                signalBand: band,
                inputChirpSamples: inputReference.count,
                outputChirpSamples: playbackChirp.count,
                chirpDuration: chirpDuration,
                captureDuration: captureDuration,
                generatedOutputChirp: playbackChirp,
                playbackClockAnchor: playbackClockAnchor,
                cadenceIMUAvailable: motionCapture?.available,
                summary: summary
            )
            try summary.csv.data(using: .utf8)?.write(to: framesURL, options: .atomic)
            if let motionCSV {
                try motionCSV.data(using: .utf8)?.write(to: imuURL, options: .atomic)
            }
            try writeJSON(metadata, to: metadataURL)
            status = summary.medianSNRDB >= 10
                ? "Peak found: \(String(format: "%.1f", summary.medianSNRDB)) dB SNR"
                : "Weak peak: \(String(format: "%.1f", summary.medianSNRDB)) dB SNR"
        } catch {
            input.removeTap(onBus: 0)
            player.stop()
            engine.stop()
            try? session.setActive(false)
            throw error
        }

        try session.setActive(false)

        resultFiles = [inputURL, referenceURL, framesURL, metadataURL]
        if stage == .cadence || stage == .perFinger || stage == .interleavedFinger {
            resultFiles.append(imuURL)
        }
        hasResults = true
    }

    private func metadataObject(
        stage: AudioGateStage,
        snapshot: AudioSessionSnapshot,
        inputRate: Double,
        outputRate: Double,
        signalBand: (start: Double, end: Double)? = nil,
        inputChirpSamples: Int? = nil,
        outputChirpSamples: Int? = nil,
        chirpDuration: Double? = nil,
        captureDuration: Double? = nil,
        generatedOutputChirp: [Float]? = nil,
        playbackClockAnchor: ClockAnchor? = nil,
        cadenceIMUAvailable: Bool? = nil,
        summary: AcousticGateSummary?
    ) -> [String: Any] {
        var object: [String: Any] = [
            "schema": "watch-acoustic-gate-v3",
            "stage": stage.rawValue,
            "requested_sample_rate_sequence_hz": snapshot.requestedSampleRates,
            "preferred_sample_rate_api_available": false,
            "sample_rate_request_results": ["96000": "API unavailable", "48000": "API unavailable"],
            "preferred_sample_rate_note": "watchOS marks setPreferredSampleRate unavailable; the granted route rate is observational",
            "session_sample_rate_hz": snapshot.actualSessionSampleRate,
            "input_sample_rate_hz": inputRate,
            "output_sample_rate_hz": outputRate,
            "session_category": snapshot.category,
            "requested_session_mode": snapshot.requestedMode,
            "session_mode": snapshot.mode,
            "available_modes": snapshot.availableModes,
            "measurement_available": snapshot.measurementAvailable,
            "input_latency_s": snapshot.inputLatency,
            "output_latency_s": snapshot.outputLatency,
            "io_buffer_duration_s": snapshot.ioBufferDuration,
            "output_route": snapshot.outputRoute,
            "system_output_volume": snapshot.outputVolume,
            "player_volume": 1.0,
            "mixer_output_volume": 1.0,
            "digital_chirp_peak": chirpDriveLevel.amplitude,
            "chirp_amplitude_id": chirpDriveLevel.rawValue,
            "strap_tension": strapTension.rawValue,
            "arm_posture": armPosture.rawValue,
            "watch_model": WKInterfaceDevice.current().model,
            "watch_localized_model": WKInterfaceDevice.current().localizedModel,
            "watch_system_version": WKInterfaceDevice.current().systemVersion,
            "watch_os_version_detail": ProcessInfo.processInfo.operatingSystemVersionString,
            "wrist_side": physicalWristSide.rawValue,
            "crown_side": physicalCrownSide.rawValue,
            "configured_wrist_side": detectedWristSide,
            "configured_crown_side": detectedCrownSide,
            "geometry_label_source": "manual_picker",
        ]
        if let signalBand {
            let inputChirpSamples = inputChirpSamples ?? 600
            object["chirp_samples"] = inputChirpSamples
            object["output_chirp_samples"] = outputChirpSamples ?? inputChirpSamples
            object["chirp_duration_s"] = chirpDuration ?? (Double(inputChirpSamples) / inputRate)
            object["start_frequency_hz"] = signalBand.start
            object["end_frequency_hz"] = signalBand.end
            object["chirp_frame_rate_hz"] = inputRate / Double(inputChirpSamples)
            object["duration_s"] = captureDuration ?? 8.0
            object["band_mode"] = bandMode.rawValue
            object["implicit_output_sample_rate_conversion"] = false
            object["playback_source_sample_rate_hz"] =
                (stage == .perFinger || stage == .interleavedFinger
                    || stage == .rangeCalibration) ? inputRate : outputRate
            object["implicit_output_sample_rate_conversion"] = stage == .perFinger
                || stage == .interleavedFinger
                || stage == .rangeCalibration
            if let generatedOutputChirp, !generatedOutputChirp.isEmpty {
                object["generated_output_chirp_min"] = generatedOutputChirp.min() ?? 0
                object["generated_output_chirp_max"] = generatedOutputChirp.max() ?? 0
                object["generated_output_chirp_mean"] = generatedOutputChirp.reduce(0.0) {
                    $0 + Double($1)
                } / Double(generatedOutputChirp.count)
            }
        }
        if let playbackClockAnchor {
            object["playback_clock_anchor"] = [
                "wall_unix_ns": playbackClockAnchor.wallUnixNS,
                "uptime_s": playbackClockAnchor.uptimeSeconds,
            ]
            object["playback_clock_note"] = "Captured immediately before AVAudioPlayerNode.play()"
        }
        if stage == .outward {
            object["nominal_gross_target_cues"] = Self.grossTargetCues
        }
        if stage == .cadence {
            object["cadence_condition"] = cadenceCondition.rawValue
            if let frequencyHz = cadenceCondition.frequencyHz {
                object["commanded_cycle_frequency_hz"] = frequencyHz
            } else {
                object["commanded_cycle_frequency_hz"] = NSNull()
            }
            object["cadence_protocol"] = "one complete open-close-open cycle per period"
            object["cadence_visual_cue"] = "analysis/cadence_metronome.html"
            object["cadence_imu_available"] = cadenceIMUAvailable ?? false
            object["cadence_chirp_note"] = "10 ms is exact at 48 kHz input and 44.1 kHz output; WatchHand uses 12.5 ms on a symmetric 48 kHz route"
        }
        if stage == .perFinger {
            object["per_finger_condition"] = perFingerCondition.rawValue
            object["commanded_cycle_frequency_hz"] = perFingerCondition.isStill ? NSNull() : 1.0
            object["cadence_protocol"] = "one complete relaxed-flexed-relaxed cycle per second"
            object["cadence_visual_cue"] = "analysis/per_finger_metronome.html"
            object["cadence_imu_available"] = cadenceIMUAvailable ?? false
            object["bounded_test_order"] = PerFingerCondition.allCases.map(\.rawValue)
            object["chirp_clock_note"] = "600 samples at the 48 kHz player/input source; AVAudioEngine converts continuously to the measured output route"
        }
        if stage == .interleavedFinger {
            object["interleaved_round"] = interleavedFingerRound.rawValue
            object["interleaved_finger_cues"] = Self.interleavedFingerCueMetadata(
                round: interleavedFingerRound
            )
            object["interleaved_protocol"] = "4 s trials: 1 s relax, 1.5 s flex and hold, 1.5 s relax"
            object["interleaved_labels"] = ["thumb", "index", "pinky"]
            object["cadence_imu_available"] = cadenceIMUAvailable ?? false
            object["chirp_clock_note"] = "600 samples at the 48 kHz player/input source; AVAudioEngine converts continuously to the measured output route"
        }
        if stage == .rangeCalibration {
            if let centimeters = rangeCalibrationDistance.centimeters {
                let targetDistanceMeters = centimeters / 100.0
                // Approximate the speaker/microphone spacing by the case width. For a
                // parallel reflector, the echo path is the source-to-image-receiver
                // distance; profiles are then expressed relative to the direct path.
                let speakerMicrophoneSeparationMeters = 0.04
                let reflectedPathMeters = hypot(
                    2.0 * targetDistanceMeters,
                    speakerMicrophoneSeparationMeters
                )
                let directRelativePathMeters =
                    reflectedPathMeters - speakerMicrophoneSeparationMeters
                let lagSampleDistanceMeters = 343.0 / inputRate
                object["range_calibration_distance_cm"] = centimeters
                object["predicted_direct_relative_bin"] =
                    directRelativePathMeters / lagSampleDistanceMeters
                object["predicted_monostatic_bin_from_direct_origin"] =
                    targetDistanceMeters / (343.0 / (2.0 * inputRate))
                object["assumed_speaker_microphone_separation_m"] =
                    speakerMicrophoneSeparationMeters
            } else {
                object["range_calibration_distance_cm"] = NSNull()
                object["predicted_direct_relative_bin"] = NSNull()
                object["predicted_monostatic_bin_from_direct_origin"] = NSNull()
                object["assumed_speaker_microphone_separation_m"] = 0.04
            }
            object["range_calibration_condition"] = rangeCalibrationDistance.rawValue
            object["range_calibration_protocol"] = "stationary flat reflector centered above and parallel to Watch screen; distance is the perpendicular screen-to-reflector gap"
            object["range_calibration_order"] = RangeCalibrationDistance.allCases.map(\.rawValue)
            object["range_calibration_waveform"] = "600-sample cosine-tapered chirp plus 600-sample silent guard"
            object["active_chirp_samples"] = (inputChirpSamples ?? 1_200) / 2
            object["guard_samples"] = (inputChirpSamples ?? 1_200) / 2
            object["correlation_main_lobe_half_width_bins"] = 32
            object["unambiguous_range_m"] =
                343.0 * Double(inputChirpSamples ?? 1_200) / (2.0 * inputRate)
        }
        if let orientation = stage.orientation {
            object["sensing_orientation"] = orientation
            object["acoustic_target_direction"] = orientation
            object["wrist_mount_side"] = wristMountSide.rawValue
            object["recommended_wrist_mount_side"] = stage.recommendedMountSide?.rawValue
            object["uses_recommended_wrist_mount_side"] = wristMountSide == stage.recommendedMountSide
            object["reference_design"] = stage == .inward ? "EchoForce" : "WatchHand"
            object["watchhand_band_faithful"] = (stage == .outward || stage == .cadence
                || stage == .perFinger || stage == .interleavedFinger
                || stage == .rangeCalibration)
                && bandMode == .reference
            object["echoforce_band_faithful"] = stage == .inward
                && bandMode == .reference
                && min(inputRate, outputRate) >= 80_000
        }
        if let summary {
            object["summary"] = [
                "frame_count": summary.frameCount,
                "median_peak_bin": summary.medianPeakBin,
                "median_peak_magnitude": summary.medianPeakMagnitude,
                "median_snr_db": summary.medianSNRDB,
                "jitter_bins_last_100": summary.jitterBins,
                "peak_trend_first_2s_db": summary.twoSecondTrendDB,
                "median_differential_energy": summary.medianDifferentialEnergy,
            ]
        }
        return object
    }

    private func saveFailure(_ error: Error) {
        let session = AVAudioSession.sharedInstance()
        let url = documentsURL(filename: "audio_gate_failed_\(Self.timestamp())_metadata.json")
        let object: [String: Any] = [
            "schema": "watch-acoustic-gate-v3",
            "stage": selectedStage.rawValue,
            "error": error.localizedDescription,
            "record_permission": String(describing: AVAudioApplication.shared.recordPermission),
            "requested_sample_rate_sequence_hz": [96_000, 48_000],
            "preferred_sample_rate_api_available": false,
            "sample_rate_request_results": ["96000": "API unavailable", "48000": "API unavailable"],
            "session_sample_rate_hz": session.sampleRate,
            "session_mode": session.mode.rawValue,
            "requested_session_mode": selectedStage == .outputLevel
                ? sessionMode.rawValue
                : ProbeAudioSessionMode.measurement.rawValue,
            "available_modes": session.availableModes.map(\.rawValue),
            "measurement_available": session.availableModes.contains(.measurement),
            "wrist_mount_side": wristMountSide.rawValue,
            "wrist_side": physicalWristSide.rawValue,
            "crown_side": physicalCrownSide.rawValue,
            "configured_wrist_side": detectedWristSide,
            "configured_crown_side": detectedCrownSide,
            "geometry_label_source": "manual_picker",
            "band_mode": bandMode.rawValue,
            "digital_chirp_peak": chirpDriveLevel.amplitude,
            "chirp_amplitude_id": chirpDriveLevel.rawValue,
            "system_output_volume": session.outputVolume,
            "player_volume": 1.0,
            "mixer_output_volume": 1.0,
            "strap_tension": strapTension.rawValue,
            "arm_posture": armPosture.rawValue,
        ]
        try? writeJSON(object, to: url)
        resultFiles = [url]
        hasResults = true
        try? session.setActive(false)
    }

    private func writeJSON(_ object: [String: Any], to url: URL) throws {
        let data = try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: url, options: .atomic)
    }

    private func documentsURL(filename: String) -> URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent(filename)
    }

    private func resetReadout() {
        peakBin = 0
        peakMagnitude = 0
        snrDB = 0
        jitterBins = 0
        peakTrendDB = 0
        differentialEnergy = 0
        differentialProfile = [Double](repeating: 0, count: 60)
    }

    private func refreshDeviceGeometry() {
        let device = WKInterfaceDevice.current()
        switch device.wristLocation {
        case .left: detectedWristSide = "left"
        case .right: detectedWristSide = "right"
        @unknown default: detectedWristSide = "unknown"
        }
        switch device.crownOrientation {
        case .left: detectedCrownSide = "left"
        case .right: detectedCrownSide = "right"
        @unknown default: detectedCrownSide = "unknown"
        }
    }

    private static func makeChirpSamples(
        sampleRate: Double,
        duration: Double,
        startFrequency: Double,
        endFrequency: Double,
        amplitude: Double,
        useCosineWindow: Bool = false
    ) -> [Float] {
        let frameLength = Int((sampleRate * duration).rounded())
        let edgeSamples = max(1, Int((sampleRate * 0.0007).rounded()))
        let slope = (endFrequency - startFrequency) / duration
        return (0..<frameLength).map { index in
            let time = Double(index) / sampleRate
            let phase = 2 * Double.pi * (startFrequency * time + 0.5 * slope * time * time)
            let edge = useCosineWindow
                ? sin(Double.pi * (Double(index) + 0.5) / Double(frameLength))
                : min(
                    Double(index) / Double(edgeSamples),
                    Double(frameLength - index - 1) / Double(edgeSamples),
                    1
                )
            return Float(amplitude * max(0, edge) * sin(phase))
        }
    }

    private static func centered(_ samples: [Float]) -> [Float] {
        let mean = samples.reduce(0.0) { $0 + Double($1) } / Double(samples.count)
        return samples.map { Float(Double($0) - mean) }
    }

    private static let grossTargetCues: [[String: Any]] = [
        ["label": "present", "start_s": 0.0, "end_s": 2.0],
        ["label": "absent", "start_s": 2.0, "end_s": 3.0],
        ["label": "present", "start_s": 3.0, "end_s": 4.0],
        ["label": "absent", "start_s": 4.0, "end_s": 5.0],
        ["label": "present", "start_s": 5.0, "end_s": 6.0],
        ["label": "absent", "start_s": 6.0, "end_s": 7.0],
        ["label": "present", "start_s": 7.0, "end_s": 8.0],
    ]

    private static func interleavedFingerLabels(
        round: InterleavedFingerRound
    ) -> [String] {
        let block: [String] = switch round {
        case .round1: ["thumb", "index", "pinky", "index", "pinky", "thumb", "pinky", "thumb", "index"]
        case .round2: ["index", "thumb", "pinky", "pinky", "index", "thumb", "thumb", "pinky", "index"]
        case .round3: ["pinky", "index", "thumb", "thumb", "pinky", "index", "index", "thumb", "pinky"]
        case .round4: ["thumb", "pinky", "index", "pinky", "index", "thumb", "index", "thumb", "pinky"]
        }
        return block + block
    }

    private static func interleavedFingerCueMetadata(
        round: InterleavedFingerRound
    ) -> [[String: Any]] {
        interleavedFingerLabels(round: round).enumerated().map { index, label in
            let start = Double(index) * 4.0
            return [
                "trial": index + 1,
                "label": label,
                "start_s": start,
                "flex_start_s": start + 1.0,
                "flex_end_s": start + 2.5,
                "end_s": start + 4.0,
            ]
        }
    }

    private static func interleavedFingerPrompt(
        at elapsed: Double,
        round: InterleavedFingerRound
    ) -> String {
        let labels = interleavedFingerLabels(round: round)
        let trial = min(labels.count - 1, max(0, Int(elapsed / 4.0)))
        guard elapsed < Double(labels.count) * 4.0 else { return "DONE" }
        let phase = elapsed - Double(trial) * 4.0
        let label = labels[trial].uppercased()
        let action = phase < 1.0
            ? "RELAX • next \(label)"
            : phase < 2.5
                ? "FLEX \(label)"
                : "RELAX"
        return "\(action)  \(trial + 1)/\(labels.count)"
    }

    private static func grossTargetPrompt(at elapsed: Double, mount: WristMountSide) -> String {
        if elapsed >= 8.0 {
            return "HOLD"
        }
        if elapsed < 2.0 || Int(elapsed.rounded(.down)) % 2 == 1 {
            return "STRAIGHT"
        }
        return mount == .dorsal ? "BEND IN" : "BEND BACK"
    }

    private static func makeRepeatedBuffer(
        format: AVAudioFormat,
        chirp: [Float],
        duration: Double
    ) throws -> AVAudioPCMBuffer {
        let frameCount = Int((format.sampleRate * duration).rounded())
        let samples = (0..<frameCount).map { chirp[$0 % chirp.count] }
        return try makeBuffer(format: format, samples: samples)
    }

    private static func makeBuffer(format: AVAudioFormat, samples: [Float]) throws -> AVAudioPCMBuffer {
        guard
            let buffer = AVAudioPCMBuffer(
                pcmFormat: format,
                frameCapacity: AVAudioFrameCount(samples.count)
            ),
            let channel = buffer.floatChannelData?[0]
        else {
            throw AudioProbeError.noAudioRoute
        }
        buffer.frameLength = AVAudioFrameCount(samples.count)
        for index in samples.indices {
            channel[index] = samples[index]
        }
        return buffer
    }

    private static func timestamp() -> String {
        ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "-")
    }
}

private struct AudioSessionSnapshot {
    let requestedMode: String
    let requestedSampleRates: [Double]
    let actualSessionSampleRate: Double
    let category: String
    let mode: String
    let availableModes: [String]
    let measurementAvailable: Bool
    let inputLatency: Double
    let outputLatency: Double
    let ioBufferDuration: Double
    let outputRoute: String
    let outputVolume: Float
}

private final class AudioFileSink: @unchecked Sendable {
    private let lock = NSLock()
    private let file: AVAudioFile

    init(url: URL, settings: [String: Any]) throws {
        file = try AVAudioFile(forWriting: url, settings: settings)
    }

    func write(_ buffer: AVAudioPCMBuffer) {
        lock.lock()
        defer { lock.unlock() }
        try? file.write(from: buffer)
    }
}

private enum AudioProbeError: LocalizedError {
    case microphoneDenied
    case noAudioRoute
    case bandExceedsNyquist
    case invalidStage

    var errorDescription: String? {
        switch self {
        case .microphoneDenied: "Microphone permission was denied"
        case .noAudioRoute: "No usable full-duplex audio route is available"
        case .bandExceedsNyquist: "The selected band exceeds the route's Nyquist frequency"
        case .invalidStage: "Select an audible, outward, or inward signal stage"
        }
    }
}
