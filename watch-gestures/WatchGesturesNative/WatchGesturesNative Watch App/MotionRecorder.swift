import CoreMotion
import Foundation
import Combine
import HealthKit
import WatchConnectivity
import WatchKit

enum CaptureSource: String, CaseIterable, Identifiable {
    case standard100
    case batched200
    case rawAccel800
    case hybridIMU800

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .standard100: "Baseline 100"
        case .batched200: "Batched 200"
        case .rawAccel800: "Raw accel probe"
        case .hybridIMU800: "IMU + MMG"
        }
    }
}

enum TrialPurpose: String, CaseIterable, Identifiable {
    case gesture = "data"
    case staticPose = "static_pose"
    case transition = "transition"
    case passiveMMG = "passive_mmg"
    case speakerProbe = "speaker_probe"
    case aliasProbe = "alias_probe"
    case passiveBioacoustic = "passive_bioacoustic"
    case strapProbe = "strap_probe"
    case myotonometry = "myotonometry_salvage"

    var id: String { rawValue }
    var displayName: String {
        switch self {
        case .gesture: "Gesture"
        case .staticPose: "Static pose"
        case .transition: "Transitions"
        case .passiveMMG: "Passive MMG"
        case .speakerProbe: "Speaker gate"
        case .aliasProbe: "Aliasing gate"
        case .passiveBioacoustic: "Passive events"
        case .strapProbe: "Strap sweep"
        case .myotonometry: "Myoton salvage"
        }
    }
}

enum BioacousticEventClass: String, CaseIterable, Identifiable {
    case indexThumbTap = "index_thumb_tap"
    case middleThumbTap = "middle_thumb_tap"
    case ringThumbTap = "ring_thumb_tap"
    case pinkyThumbTap = "pinky_thumb_tap"
    case fingerSnap = "finger_snap"
    case surfaceScratch = "surface_scratch"
    case rapidFlex = "rapid_flex"

    var id: String { rawValue }
    var displayName: String {
        switch self {
        case .indexThumbTap: "Index-thumb taps"
        case .middleThumbTap: "Middle-thumb taps"
        case .ringThumbTap: "Ring-thumb taps"
        case .pinkyThumbTap: "Pinky-thumb taps"
        case .fingerSnap: "Finger snaps"
        case .surfaceScratch: "Scratch surface"
        case .rapidFlex: "Rapid flex"
        }
    }
}

enum MMGForceLevel: Int, CaseIterable, Identifiable {
    case rest = 0
    case twenty = 20
    case forty = 40
    case sixty = 60
    case seventyFive = 75

    var id: Int { rawValue }
    var displayName: String { rawValue == 0 ? "Rest" : "\(rawValue)% MVC" }
}

enum MMGProtocolMode: String, CaseIterable, Identifiable {
    case subjectivePilot = "subjective_pilot"
    case measuredMVC = "measured_mvc"

    var id: String { rawValue }
    var displayName: String {
        switch self {
        case .subjectivePilot: "Subjective pilot"
        case .measuredMVC: "Measured MVC"
        }
    }
}

enum MMGEffortLevel: String, CaseIterable, Identifiable {
    case relaxed
    case regular
    case firm

    var id: String { rawValue }
    var displayName: String { rawValue.capitalized }
}

enum StrapTension: String, CaseIterable, Identifiable {
    case loose
    case medium
    case tight

    var id: String { rawValue }
    var displayName: String { rawValue.capitalized }
}

@MainActor
final class MotionRecorder: NSObject, ObservableObject {
    @Published var selectedLabel: FingerLabel = .baseline
    @Published var isSyncTrial = false
    @Published var captureSource: CaptureSource = .standard100
    @Published var trialPurpose: TrialPurpose = .passiveMMG
    @Published var selectedHaptic: HapticProbeType = .click
    @Published var mmgProtocolMode: MMGProtocolMode = .subjectivePilot
    @Published var mmgEffortLevel: MMGEffortLevel = .relaxed
    @Published var mmgForceLevel: MMGForceLevel = .rest
    @Published var strapTension: StrapTension = .medium
    @Published var bioacousticEventClass: BioacousticEventClass = .indexThumbTap
    @Published private(set) var isStarting = false
    @Published private(set) var isRecording = false
    @Published private(set) var isStopping = false
    @Published private(set) var completedTrials = 0
    @Published private(set) var sampleCount = 0
    @Published private(set) var measuredSampleRate = 0.0
    @Published private(set) var captureMode = "Idle"
    @Published private(set) var status = "Ready"
    @Published private(set) var currentTrialDescription = "None"
    @Published private(set) var capabilitySummary = "Checking sensors..."
    @Published private(set) var isHapticProbeRunning = false
    @Published private(set) var isSpeakerProbeRunning = false
    @Published private(set) var isExporting = false

    private let sensorManager = CMBatchedSensorManager()
    private let fallbackMotionManager = CMMotionManager()
    private let fallbackMotionQueue: OperationQueue = {
        let queue = OperationQueue()
        queue.name = "WatchGestures.motion"
        queue.maxConcurrentOperationCount = 1
        queue.qualityOfService = .userInitiated
        return queue
    }()
    private let csvStore = CSVStore()
    private let manifestStore = TrialManifestStore()
    private let sensorEventStore = SensorEventStore()
    private let fallbackBuffer = MotionSampleBuffer()
    private let sensorEventBuffer = SensorEventBuffer()
    private let exporter = WatchConnectivityExporter()
    private let healthStore = HKHealthStore()
    private let speakerToneRunner = SpeakerToneRunner()

    private var workoutSession: HKWorkoutSession?
    private var startupTask: Task<Void, Never>?
    private var motionTask: Task<Void, Never>?
    private var rawAccelerometerTask: Task<Void, Never>?
    private var hapticTask: Task<Void, Never>?
    private var speakerTask: Task<Void, Never>?
    private var activeTrial: ActiveTrial?
    @Published private(set) var nextTrialID = 1
    private var firstSampleIndex = 0
    private var firstSampleTimestamp: TimeInterval?
    private var lastSampleTimestamp: TimeInterval?
    private var trialSampleCount = 0
    private var batchCount = 0
    private var totalBatchSamples = 0
    private var firstBatchDeliveryUptime: TimeInterval?
    private var lastBatchDeliveryUptime: TimeInterval?
    private var probeRuntimeError: String?
    private var workoutWasActiveForTrial = false
    private var pendingButtonStartUnixNS: Int64?
    private var captureSessionID = UUID().uuidString

    // Kept false for M1. Enable only for a later raw-accel/tap experiment with a separate schema.
    private let captureRawAccelerometer = false

    var csvURL: URL {
        csvStore.fileURL
    }

    var manifestURL: URL {
        manifestStore.fileURL
    }

    var sensorEventsURL: URL {
        sensorEventStore.fileURL
    }

    func prepare() async {
        await csvStore.ensureHeader()
        await manifestStore.ensureFile()
        await sensorEventStore.ensureHeader()
        let summary = await csvStore.summary()
        let manifestSummary = await manifestStore.summary()
        sampleCount = summary.rowCount
        completedTrials = max(summary.trialCount, manifestSummary.trialCount)
        nextTrialID = max(summary.maxTrialID, manifestSummary.maxTrialID) + 1
        capabilitySummary = Self.capabilitySummaryText()
        exporter.activate()

        do {
            try await requestHealthAuthorization()
            status = "Ready"
        } catch {
            status = "Ready for standard motion; workout unavailable"
        }
    }

    func startTrial() {
        guard !isRecording, !isStarting, !isStopping else { return }
        if highRatePurpose {
            captureSource = .rawAccel800
            isSyncTrial = false
        }
        guard captureSource == .rawAccel800 || fallbackMotionManager.isDeviceMotionAvailable else {
            status = "Device motion is unavailable on this watch"
            return
        }

        isStarting = true
        pendingButtonStartUnixNS = Self.unixNowNS()
        status = "Starting motion capture..."
        startupTask = Task { [weak self] in
            await self?.beginTrial()
        }
    }

    private func beginTrial() async {
        let isRawProbe = captureSource == .rawAccel800
        let isHybrid = captureSource == .hybridIMU800
        let capturesRawAccelerometer = isRawProbe || isHybrid
        var shouldTryBatched = captureSource == .batched200 && CMBatchedSensorManager.isDeviceMotionSupported

        do {
            status = (shouldTryBatched || capturesRawAccelerometer)
                ? "Starting workout for high-rate capture..."
                : "Starting workout..."
            try startWorkout()
            try await waitForWorkoutToRun()
        } catch is CancellationError {
            isStarting = false
            return
        } catch {
            if shouldTryBatched || isRawProbe {
                shouldTryBatched = false
            }
            workoutSession?.end()
            workoutSession = nil
        }

        guard !Task.isCancelled else {
            isStarting = false
            return
        }

        let kind: String
        if isRawProbe && highRatePurpose {
            kind = trialPurpose.rawValue
        } else if isRawProbe {
            kind = "probe_raw_accelerometer"
        } else if isSyncTrial {
            kind = "sync"
        } else if captureSource == .batched200 {
            kind = "probe_device_motion"
        } else {
            kind = trialPurpose.rawValue
        }

        let trial = ActiveTrial(
            id: nextTrialID,
            label: (isSyncTrial || isRawProbe) ? FingerLabel.baseline.rawValue : selectedLabel.rawValue,
            kind: kind,
            clockAnchor: ClockAnchor.capture(),
            buttonStartUnixNS: pendingButtonStartUnixNS ?? Self.unixNowNS(),
            captureMode: "Starting",
            experimentMetadata: experimentMetadata(for: kind)
        )
        activeTrial = trial
        workoutWasActiveForTrial = workoutSession?.state == .running
        isRecording = true
        isStarting = false
        if isSyncTrial {
            currentTrialDescription = "#\(trial.id) Sync"
        } else if trial.kind == TrialPurpose.passiveMMG.rawValue {
            let condition = mmgProtocolMode == .subjectivePilot
                ? mmgEffortLevel.displayName
                : mmgForceLevel.displayName
            currentTrialDescription = "#\(trial.id) MMG \(condition)"
        } else if trial.kind == TrialPurpose.speakerProbe.rawValue {
            currentTrialDescription = "#\(trial.id) Speaker gate"
        } else if trial.kind == TrialPurpose.aliasProbe.rawValue {
            currentTrialDescription = "#\(trial.id) Aliasing gate"
        } else if trial.kind == TrialPurpose.passiveBioacoustic.rawValue {
            currentTrialDescription = "#\(trial.id) \(bioacousticEventClass.displayName)"
        } else if trial.kind == TrialPurpose.strapProbe.rawValue {
            currentTrialDescription = "#\(trial.id) Strap \(strapTension.displayName)"
        } else if trial.kind == TrialPurpose.myotonometry.rawValue {
            currentTrialDescription = "#\(trial.id) Myoton \(selectedHaptic.displayName)"
        } else {
            currentTrialDescription = "#\(trial.id) \(selectedLabel.displayName)"
        }
        firstSampleIndex = sampleCount
        firstSampleTimestamp = nil
        lastSampleTimestamp = nil
        trialSampleCount = 0
        batchCount = 0
        totalBatchSamples = 0
        firstBatchDeliveryUptime = nil
        lastBatchDeliveryUptime = nil
        probeRuntimeError = nil
        measuredSampleRate = 0

        if isHybrid {
            startHybridMotionStream()
        } else if isRawProbe {
            startRawAccelerometerProbe()
        } else if shouldTryBatched {
            startBatchedMotionStream()
        } else {
            let reason = captureSource == .standard100
                ? "100 Hz baseline."
                : "200 Hz is unavailable; using 100 Hz."
            startFallbackMotionStream(reason: reason)
        }
    }

    private func startRawAccelerometerProbe() {
        guard CMBatchedSensorManager.isAccelerometerSupported else {
            finishFailedTrial("Raw batched accelerometer is not supported")
            return
        }

        captureMode = "Raw accel probe"
        activeTrial?.captureMode = captureMode
        status = "Recording raw accelerometer batches"
        startRawAccelerometerStream()
    }

    private func startHybridMotionStream() {
        guard CMBatchedSensorManager.isAccelerometerSupported else {
            finishFailedTrial("Raw batched accelerometer is not supported")
            return
        }
        startFallbackMotionStream(
            reason: "Recording synchronized fused motion and raw acceleration.",
            includeAuxiliarySensorEvents: false,
            mode: "100 Hz IMU + raw 800 Hz"
        )
        startRawAccelerometerStream()
    }

    private func startRawAccelerometerStream() {
        rawAccelerometerTask = Task { [weak self] in
            guard let self else { return }
            do {
                for try await batch in sensorManager.accelerometerUpdates() {
                    if Task.isCancelled { break }
                    await ingestRawAccelerometer(batch, deliveredAt: ProcessInfo.processInfo.systemUptime)
                }
            } catch is CancellationError {
                return
            } catch {
                probeRuntimeError = error.localizedDescription
                finishFailedTrial("Raw accelerometer failed: \(error.localizedDescription)")
            }
        }
    }

    private func startBatchedMotionStream() {
        captureMode = "Batched 200 Hz"
        activeTrial?.captureMode = captureMode
        status = "Recording \(currentTrialDescription)"
        motionTask = Task { [weak self] in
            guard let self else { return }
            do {
                for try await batch in sensorManager.deviceMotionUpdates() {
                    if Task.isCancelled { break }
                    registerBatch(count: batch.count, deliveredAt: ProcessInfo.processInfo.systemUptime)
                    await ingest(batch)
                }
            } catch is CancellationError {
                return
            } catch {
                switchToFallback(after: error)
            }
        }
    }

    private func switchToFallback(after error: Error) {
        guard isRecording else { return }
        sensorManager.stopDeviceMotionUpdates()
        sensorManager.stopAccelerometerUpdates()
        motionTask = nil
        workoutSession?.end()
        workoutSession = nil

        startFallbackMotionStream(reason: "200 Hz unavailable (\(error.localizedDescription)).")
    }

    private func startFallbackMotionStream(
        reason: String,
        includeAuxiliarySensorEvents: Bool = true,
        mode: String = "Standard <=100 Hz"
    ) {
        guard fallbackMotionManager.isDeviceMotionAvailable else {
            finishFailedTrial("Standard device motion is unavailable")
            return
        }

        captureMode = mode
        activeTrial?.captureMode = captureMode
        status = "\(reason) Recording \(currentTrialDescription)"
        _ = fallbackBuffer.drain()
        _ = sensorEventBuffer.drain()
        fallbackMotionManager.deviceMotionUpdateInterval = 1.0 / 100.0
        fallbackMotionManager.accelerometerUpdateInterval = 1.0 / 100.0
        fallbackMotionManager.gyroUpdateInterval = 1.0 / 100.0
        let buffer = fallbackBuffer
        let eventBuffer = sensorEventBuffer
        fallbackMotionManager.startDeviceMotionUpdates(to: fallbackMotionQueue) { [weak self] motion, error in
            if let motion {
                buffer.append(MotionSample(motion))
            } else if let error {
                Task { @MainActor [weak self] in
                    self?.finishFailedTrial("Motion failed: \(error.localizedDescription)")
                }
            }
        }
        if includeAuxiliarySensorEvents {
            fallbackMotionManager.startAccelerometerUpdates(to: fallbackMotionQueue) { data, _ in
                guard let data else { return }
                eventBuffer.append(
                    SensorEvent(
                        stream: "accelerometer",
                        timestamp: data.timestamp,
                        x: data.acceleration.x,
                        y: data.acceleration.y,
                        z: data.acceleration.z
                    )
                )
            }
            fallbackMotionManager.startGyroUpdates(to: fallbackMotionQueue) { data, _ in
                guard let data else { return }
                eventBuffer.append(
                    SensorEvent(
                        stream: "gyro",
                        timestamp: data.timestamp,
                        x: data.rotationRate.x,
                        y: data.rotationRate.y,
                        z: data.rotationRate.z
                    )
                )
            }
        }

        motionTask = Task { [weak self] in
            while !Task.isCancelled {
                do {
                    try await Task.sleep(for: .milliseconds(200))
                } catch {
                    break
                }
                guard let self else { return }
                await self.ingest(self.fallbackBuffer.drain())
                await self.ingestSensorEvents(self.sensorEventBuffer.drain())
            }
        }
    }

    func stopTrial() {
        beginStopping()
    }

    func runHapticProbe() {
        guard isRecording, !isHapticProbeRunning else { return }
        isHapticProbeRunning = true
        let haptic = selectedHaptic
        let isMyotonometry = activeTrial?.kind == TrialPurpose.myotonometry.rawValue
        hapticTask = Task { [weak self] in
            guard let self else { return }
            defer {
                isHapticProbeRunning = false
                hapticTask = nil
            }
            if isMyotonometry {
                for repetition in 0..<20 {
                    if Task.isCancelled { return }
                    sensorEventBuffer.append(
                        SensorEvent(
                            stream: "myoton_haptic_\(haptic.rawValue)",
                            timestamp: ProcessInfo.processInfo.systemUptime,
                            x: 2.0,
                            y: Double(repetition),
                            z: 20.0
                        )
                    )
                    WKInterfaceDevice.current().play(haptic.watchType)
                    status = "Impulse \(repetition + 1) / 20"
                    do {
                        try await Task.sleep(for: .seconds(2))
                    } catch {
                        return
                    }
                }
                status = "Myoton impulses complete"
                return
            }
            let intervals = [1.0, 0.5, 0.25, 0.125]
            for interval in intervals {
                for repetition in 0..<3 {
                    if Task.isCancelled { return }
                    let marker = SensorEvent(
                        stream: "haptic_\(haptic.rawValue)",
                        timestamp: ProcessInfo.processInfo.systemUptime,
                        x: interval,
                        y: Double(repetition),
                        z: 0
                    )
                    sensorEventBuffer.append(marker)
                    WKInterfaceDevice.current().play(haptic.watchType)
                    status = "Haptic \(haptic.displayName), \(Int(interval * 1_000)) ms"
                    do {
                        try await Task.sleep(for: .seconds(interval))
                    } catch {
                        return
                    }
                }
                do {
                    try await Task.sleep(for: .seconds(1))
                } catch {
                    return
                }
            }
            status = "Haptic sweep complete"
        }
    }

    func cancelHapticProbe() {
        guard isHapticProbeRunning else { return }
        hapticTask?.cancel()
        hapticTask = nil
        isHapticProbeRunning = false
        status = "Haptic sequence cancelled"
    }

    func runSpeakerProbe() {
        guard
            isRecording,
            activeTrial?.kind == TrialPurpose.speakerProbe.rawValue
                || activeTrial?.kind == TrialPurpose.aliasProbe.rawValue
                || activeTrial?.kind == TrialPurpose.strapProbe.rawValue,
            !isSpeakerProbeRunning
        else { return }

        let kind = activeTrial?.kind
        let frequencies: [Double]
        let toneDuration: Double
        let amplitude: Double
        let markerPrefix: String
        if kind == TrialPurpose.aliasProbe.rawValue {
            frequencies = Self.aliasProbeFrequencies
            toneDuration = 2.0
            amplitude = Self.aliasProbeAmplitude
            markerPrefix = "alias_tone"
        } else if kind == TrialPurpose.strapProbe.rawValue {
            frequencies = Self.strapProbeFrequencies
            toneDuration = 1.0
            amplitude = Self.speakerProbeAmplitude
            markerPrefix = "strap_tone"
        } else {
            frequencies = Self.speakerProbeFrequencies
            toneDuration = 2.0
            amplitude = Self.speakerProbeAmplitude
            markerPrefix = "speaker_tone"
        }

        isSpeakerProbeRunning = true
        speakerTask = Task { [weak self] in
            guard let self else { return }
            do {
                let result = try await speakerToneRunner.run(
                    frequencies: frequencies,
                    toneDuration: toneDuration,
                    amplitude: amplitude
                ) { marker in
                    self.sensorEventBuffer.append(
                        SensorEvent(
                            stream: marker.isStart ? "\(markerPrefix)_start" : "\(markerPrefix)_end",
                            timestamp: marker.timestamp,
                            x: marker.frequency,
                            y: marker.amplitude,
                            z: marker.outputSampleRate
                        )
                    )
                    self.status = marker.isStart
                        ? "Speaker \(Int(marker.frequency)) Hz"
                        : "Speaker gap"
                }
                activeTrial?.experimentMetadata?.speakerOutputSampleRateHz = result.outputSampleRate
                activeTrial?.experimentMetadata?.speakerOutputRoute = result.outputRoute
                activeTrial?.experimentMetadata?.speakerSystemOutputVolume = result.systemOutputVolume
                status = kind == TrialPurpose.aliasProbe.rawValue
                    ? "Aliasing gate complete"
                    : kind == TrialPurpose.strapProbe.rawValue
                        ? "Strap sweep complete"
                        : "Speaker gate complete"
            } catch is CancellationError {
                status = "Speaker gate cancelled"
            } catch {
                probeRuntimeError = error.localizedDescription
                status = "Speaker gate failed: \(error.localizedDescription)"
            }
            isSpeakerProbeRunning = false
        }
    }

    func cancelSpeakerProbe() {
        guard isSpeakerProbeRunning else { return }
        speakerTask?.cancel()
        speakerTask = nil
        speakerToneRunner.stop()
        isSpeakerProbeRunning = false
        status = "Speaker gate cancelled"
    }

    private func beginStopping(errorMessage: String? = nil) {
        guard isRecording || isStarting else { return }
        if activeTrial != nil {
            activeTrial?.buttonStopUnixNS = Self.unixNowNS()
        }
        startupTask?.cancel()
        startupTask = nil
        hapticTask?.cancel()
        hapticTask = nil
        isHapticProbeRunning = false
        speakerTask?.cancel()
        speakerTask = nil
        speakerToneRunner.stop()
        isSpeakerProbeRunning = false
        let activeMotionTask = motionTask
        let activeRawAccelerometerTask = rawAccelerometerTask
        activeMotionTask?.cancel()
        activeRawAccelerometerTask?.cancel()
        motionTask = nil
        rawAccelerometerTask = nil
        sensorManager.stopDeviceMotionUpdates()
        fallbackMotionManager.stopDeviceMotionUpdates()
        fallbackMotionManager.stopAccelerometerUpdates()
        fallbackMotionManager.stopGyroUpdates()
        workoutSession?.end()
        workoutSession = nil

        isStarting = false
        isRecording = false
        isStopping = activeTrial != nil
        captureMode = isStopping ? "Finishing" : "Idle"

        guard activeTrial != nil else {
            pendingButtonStartUnixNS = nil
            status = errorMessage ?? "Capture cancelled"
            return
        }

        status = "Saving trial..."
        Task { [weak self] in
            await activeMotionTask?.value
            await activeRawAccelerometerTask?.value
            guard let self else { return }
            await self.ingest(self.fallbackBuffer.drain())
            await self.ingestSensorEvents(self.sensorEventBuffer.drain())
            await self.csvStore.flush()
            await self.sensorEventStore.flush()
            await self.finishStoppedTrial(errorMessage: errorMessage)
        }
    }

    private func finishStoppedTrial(errorMessage: String?) async {
        let capturedSamples = trialSampleCount
        if
            let trial = activeTrial,
            capturedSamples > 0,
            let firstSampleTimestamp,
            let lastSampleTimestamp
        {
            await manifestStore.append(
                TrialManifestEntry(
                    schema: "watch-gesture-trial-timing-v1",
                    sessionID: captureSessionID,
                    trial: trial.id,
                    label: trial.label,
                    kind: trial.kind,
                    clockAnchor: trial.clockAnchor,
                    buttonStartUnixNS: trial.buttonStartUnixNS,
                    buttonStopUnixNS: trial.buttonStopUnixNS ?? Self.unixNowNS(),
                    firstMotionTimestamp: firstSampleTimestamp,
                    lastMotionTimestamp: lastSampleTimestamp,
                    sampleCount: capturedSamples,
                    sampleRateHz: measuredSampleRate,
                    captureMode: trial.captureMode,
                    deviceMetadata: Self.deviceMetadata(),
                    probeMetrics: probeMetrics(),
                    experimentMetadata: trial.experimentMetadata
                )
            )
            await manifestStore.flush()
            await sensorEventStore.flush()
            completedTrials += 1
            nextTrialID += 1
            status = errorMessage ?? "Saved \(capturedSamples) samples"
        } else {
            status = errorMessage ?? "No samples captured; trial was not counted"
        }
        activeTrial = nil
        pendingButtonStartUnixNS = nil
        isSyncTrial = false
        isStopping = false
        currentTrialDescription = "None"
        captureMode = "Idle"
    }

    func exportCSV() {
        guard !isRecording, !isStarting, !isStopping, !isExporting else { return }
        isExporting = true
        Task {
            await csvStore.flush()
            await manifestStore.flush()
            await sensorEventStore.flush()
            let queued = exporter.transfer(files: [csvURL, sensorEventsURL, manifestURL]) { [weak self] message in
                Task { @MainActor in
                    self?.status = message
                }
            }
            if queued {
                await csvStore.reset()
                await sensorEventStore.reset()
                await manifestStore.reset()
                captureSessionID = UUID().uuidString
                completedTrials = 0
                sampleCount = 0
                nextTrialID = 1
                measuredSampleRate = 0
                status = "Queued export; new capture batch ready"
            }
            isExporting = false
        }
    }

    private func ingest(_ batch: [CMDeviceMotion]) async {
        await ingest(batch.map(MotionSample.init))
    }

    private func ingest(_ batch: [MotionSample]) async {
        guard let trial = activeTrial, !batch.isEmpty else { return }
        let startTimestamp = trial.startTimestamp ?? batch[0].timestamp
        if activeTrial?.startTimestamp == nil {
            activeTrial?.startTimestamp = startTimestamp
        }

        let rows = batch.map { sample in
            CSVSampleRow(
                trial: trial.id,
                label: trial.label,
                t: sample.timestamp - startTimestamp,
                gravx: sample.gravx,
                gravy: sample.gravy,
                gravz: sample.gravz,
                rrx: sample.rrx,
                rry: sample.rry,
                rrz: sample.rrz,
                uax: sample.uax,
                uay: sample.uay,
                uaz: sample.uaz
            )
        }

        await csvStore.append(rows)
        sampleCount += rows.count
        trialSampleCount += rows.count
        if firstSampleTimestamp == nil {
            firstSampleTimestamp = batch[0].timestamp
        }
        lastSampleTimestamp = batch[batch.count - 1].timestamp
        updateMeasuredRate()
    }

    private func ingestSensorEvents(_ events: [SensorEvent]) async {
        guard let trial = activeTrial, !events.isEmpty else { return }
        await sensorEventStore.append(events, trial: trial.id, label: trial.label, anchor: trial.clockAnchor)
    }

    private func ingestRawAccelerometer(
        _ batch: [CMAccelerometerData],
        deliveredAt deliveryUptime: TimeInterval
    ) async {
        guard let trial = activeTrial, !batch.isEmpty else { return }
        let events = batch.map { data in
            SensorEvent(
                stream: "batched_accelerometer",
                timestamp: data.timestamp,
                x: data.acceleration.x,
                y: data.acceleration.y,
                z: data.acceleration.z
            )
        }
        await sensorEventStore.append(events, trial: trial.id, label: trial.label, anchor: trial.clockAnchor)

        registerBatch(count: batch.count, deliveredAt: deliveryUptime)
        if captureSource == .hybridIMU800 {
            status = "Hybrid: \(trialSampleCount) fused, \(totalBatchSamples) raw samples"
            return
        }
        trialSampleCount += batch.count
        firstSampleTimestamp = firstSampleTimestamp ?? batch[0].timestamp
        lastSampleTimestamp = batch[batch.count - 1].timestamp
        updateMeasuredRate()
        status = "Raw probe: \(batchCount) batches, \(trialSampleCount) samples"
    }

    private func registerBatch(count: Int, deliveredAt deliveryUptime: TimeInterval) {
        batchCount += 1
        totalBatchSamples += count
        firstBatchDeliveryUptime = firstBatchDeliveryUptime ?? deliveryUptime
        lastBatchDeliveryUptime = deliveryUptime
    }

    private func updateMeasuredRate() {
        guard
            trialSampleCount > 1,
            let firstSampleTimestamp,
            let lastSampleTimestamp,
            lastSampleTimestamp > firstSampleTimestamp
        else {
            measuredSampleRate = 0
            return
        }

        measuredSampleRate = Double(trialSampleCount - 1) / (lastSampleTimestamp - firstSampleTimestamp)
    }

    private func requestHealthAuthorization() async throws {
        guard HKHealthStore.isHealthDataAvailable() else { return }
        let workout = HKObjectType.workoutType()
        try await healthStore.requestAuthorization(toShare: [workout], read: [workout])
    }

    private func startWorkout() throws {
        let configuration = HKWorkoutConfiguration()
        configuration.activityType = .other
        configuration.locationType = .indoor

        let session = try HKWorkoutSession(healthStore: healthStore, configuration: configuration)
        session.delegate = self
        workoutSession = session
        session.startActivity(with: Date())
    }

    private func waitForWorkoutToRun() async throws {
        for _ in 0..<30 {
            try Task.checkCancellation()
            switch workoutSession?.state {
            case .running:
                return
            case .ended:
                throw RecorderError.workoutEnded
            default:
                try await Task.sleep(for: .milliseconds(100))
            }
        }
        throw RecorderError.workoutTimedOut
    }

    private func finishFailedTrial(_ message: String) {
        beginStopping(errorMessage: message)
    }

    private static func unixNowNS() -> Int64 {
        Int64((Date().timeIntervalSince1970 * 1_000_000_000).rounded())
    }

    private func experimentMetadata(for kind: String) -> ExperimentMetadata? {
        switch kind {
        case TrialPurpose.passiveMMG.rawValue:
            return ExperimentMetadata(
                protocolName: mmgProtocolMode == .subjectivePilot
                    ? "passive_mmg_subjective"
                    : TrialPurpose.passiveMMG.rawValue,
                effortLevel: mmgProtocolMode == .subjectivePilot ? mmgEffortLevel.rawValue : nil,
                eventClass: nil,
                targetForcePercent: mmgProtocolMode == .measuredMVC ? mmgForceLevel.rawValue : nil,
                strapTension: strapTension.rawValue,
                speakerAmplitude: nil,
                speakerFrequenciesHz: nil,
                speakerOutputSampleRateHz: nil,
                speakerOutputRoute: nil,
                speakerSystemOutputVolume: nil
            )
        case TrialPurpose.speakerProbe.rawValue:
            return ExperimentMetadata(
                protocolName: TrialPurpose.speakerProbe.rawValue,
                effortLevel: nil,
                eventClass: nil,
                targetForcePercent: nil,
                strapTension: strapTension.rawValue,
                speakerAmplitude: Self.speakerProbeAmplitude,
                speakerFrequenciesHz: Self.speakerProbeFrequencies,
                speakerOutputSampleRateHz: nil,
                speakerOutputRoute: nil,
                speakerSystemOutputVolume: nil
            )
        case TrialPurpose.aliasProbe.rawValue:
            return ExperimentMetadata(
                protocolName: TrialPurpose.aliasProbe.rawValue,
                effortLevel: nil,
                eventClass: nil,
                targetForcePercent: nil,
                strapTension: strapTension.rawValue,
                speakerAmplitude: Self.aliasProbeAmplitude,
                speakerFrequenciesHz: Self.aliasProbeFrequencies,
                speakerOutputSampleRateHz: nil,
                speakerOutputRoute: nil,
                speakerSystemOutputVolume: nil
            )
        case TrialPurpose.passiveBioacoustic.rawValue:
            return ExperimentMetadata(
                protocolName: TrialPurpose.passiveBioacoustic.rawValue,
                effortLevel: nil,
                eventClass: bioacousticEventClass.rawValue,
                targetForcePercent: nil,
                strapTension: strapTension.rawValue,
                speakerAmplitude: nil,
                speakerFrequenciesHz: nil,
                speakerOutputSampleRateHz: nil,
                speakerOutputRoute: nil,
                speakerSystemOutputVolume: nil
            )
        case TrialPurpose.strapProbe.rawValue:
            return ExperimentMetadata(
                protocolName: TrialPurpose.strapProbe.rawValue,
                effortLevel: "relaxed",
                eventClass: nil,
                targetForcePercent: nil,
                strapTension: strapTension.rawValue,
                speakerAmplitude: Self.speakerProbeAmplitude,
                speakerFrequenciesHz: Self.strapProbeFrequencies,
                speakerOutputSampleRateHz: nil,
                speakerOutputRoute: nil,
                speakerSystemOutputVolume: nil
            )
        case TrialPurpose.myotonometry.rawValue:
            return ExperimentMetadata(
                protocolName: TrialPurpose.myotonometry.rawValue,
                effortLevel: "relaxed",
                eventClass: nil,
                targetForcePercent: nil,
                strapTension: strapTension.rawValue,
                speakerAmplitude: nil,
                speakerFrequenciesHz: nil,
                speakerOutputSampleRateHz: nil,
                speakerOutputRoute: nil,
                speakerSystemOutputVolume: nil,
                hapticType: selectedHaptic.rawValue,
                impulseCount: 20,
                impulseIntervalSeconds: 2.0
            )
        default:
            return nil
        }
    }

    private static let speakerProbeFrequencies = [20.0, 50.0, 100.0, 200.0, 300.0]
    private static let aliasProbeFrequencies = [
        900.0, 1_000.0, 1_100.0,
        1_700.0, 1_900.0,
        2_500.0, 2_700.0,
        3_300.0, 3_500.0,
    ]
    private static let strapProbeFrequencies = [10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 65.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 300.0]
    private static let speakerProbeAmplitude = 0.35
    private static let aliasProbeAmplitude = 0.70

    private var highRatePurpose: Bool {
        switch trialPurpose {
        case .passiveMMG, .speakerProbe, .aliasProbe, .passiveBioacoustic, .strapProbe, .myotonometry:
            true
        default:
            false
        }
    }

    private static func deviceMetadata() -> WatchDeviceMetadata {
        let device = WKInterfaceDevice.current()
        device.isBatteryMonitoringEnabled = true
        let thermalState: String = switch ProcessInfo.processInfo.thermalState {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
        return WatchDeviceMetadata(
            model: device.model,
            localizedModel: device.localizedModel,
            hardwareIdentifier: Self.hardwareIdentifier(),
            systemVersion: device.systemVersion,
            systemVersionDetail: ProcessInfo.processInfo.operatingSystemVersionString,
            batteryLevel: device.batteryLevel,
            thermalState: thermalState
        )
    }

    private static func hardwareIdentifier() -> String {
        var systemInfo = utsname()
        guard uname(&systemInfo) == 0 else { return "unknown" }
        let machine = Mirror(reflecting: systemInfo.machine).children.compactMap { element -> UInt8? in
            guard let value = element.value as? Int8, value != 0 else { return nil }
            return UInt8(bitPattern: value)
        }
        return String(bytes: machine, encoding: .utf8) ?? "unknown"
    }

    private func probeMetrics() -> ProbeMetrics? {
        guard captureSource != .standard100 else { return nil }
        let meanSamples = batchCount > 0 ? Double(totalBatchSamples) / Double(batchCount) : 0
        let stream: String
        switch captureSource {
        case .rawAccel800:
            stream = "raw_accelerometer"
        case .hybridIMU800:
            stream = "device_motion_plus_raw_accelerometer"
        default:
            stream = "device_motion"
        }
        let deliveryInterval: Double
        if
            batchCount > 1,
            let firstBatchDeliveryUptime,
            let lastBatchDeliveryUptime
        {
            deliveryInterval = (lastBatchDeliveryUptime - firstBatchDeliveryUptime) / Double(batchCount - 1)
        } else {
            deliveryInterval = 0
        }
        return ProbeMetrics(
            stream: stream,
            accelerometerSupported: CMBatchedSensorManager.isAccelerometerSupported,
            deviceMotionSupported: CMBatchedSensorManager.isDeviceMotionSupported,
            authorizationStatus: Self.authorizationStatusText(),
            workoutActive: workoutWasActiveForTrial,
            batchCount: batchCount,
            meanSamplesPerBatch: meanSamples,
            meanDeliveryIntervalSeconds: deliveryInterval,
            runtimeError: probeRuntimeError
        )
    }

    private static func capabilitySummaryText() -> String {
        "Raw \(CMBatchedSensorManager.isAccelerometerSupported ? "yes" : "no") | DM \(CMBatchedSensorManager.isDeviceMotionSupported ? "yes" : "no") | \(authorizationStatusText())"
    }

    private static func authorizationStatusText() -> String {
        switch CMBatchedSensorManager.authorizationStatus {
        case .authorized: "authorized"
        case .denied: "denied"
        case .restricted: "restricted"
        case .notDetermined: "not-determined"
        @unknown default: "unknown"
        }
    }
}

extension MotionRecorder: HKWorkoutSessionDelegate {
    nonisolated func workoutSession(_ workoutSession: HKWorkoutSession, didChangeTo toState: HKWorkoutSessionState, from fromState: HKWorkoutSessionState, date: Date) {}

    nonisolated func workoutSession(_ workoutSession: HKWorkoutSession, didFailWithError error: Error) {
        Task { @MainActor in
            status = "Workout failed: \(error.localizedDescription)"
        }
    }
}

private enum RecorderError: LocalizedError {
    case workoutEnded
    case workoutTimedOut

    var errorDescription: String? {
        switch self {
        case .workoutEnded: "Workout ended before motion capture started"
        case .workoutTimedOut: "Workout did not start in time"
        }
    }
}

private struct ActiveTrial {
    let id: Int
    let label: String
    let kind: String
    let clockAnchor: ClockAnchor
    let buttonStartUnixNS: Int64
    var buttonStopUnixNS: Int64?
    var captureMode: String
    var startTimestamp: TimeInterval?
    var experimentMetadata: ExperimentMetadata?
}

private struct MotionSample: Sendable {
    let timestamp: TimeInterval
    let gravx: Double
    let gravy: Double
    let gravz: Double
    let rrx: Double
    let rry: Double
    let rrz: Double
    let uax: Double
    let uay: Double
    let uaz: Double

    init(_ motion: CMDeviceMotion) {
        timestamp = motion.timestamp
        gravx = motion.gravity.x
        gravy = motion.gravity.y
        gravz = motion.gravity.z
        rrx = motion.rotationRate.x
        rry = motion.rotationRate.y
        rrz = motion.rotationRate.z
        uax = motion.userAcceleration.x
        uay = motion.userAcceleration.y
        uaz = motion.userAcceleration.z
    }
}

private final class MotionSampleBuffer: @unchecked Sendable {
    private let lock = NSLock()
    private var samples: [MotionSample] = []

    func append(_ sample: MotionSample) {
        lock.lock()
        samples.append(sample)
        lock.unlock()
    }

    func drain() -> [MotionSample] {
        lock.lock()
        let drained = samples
        samples.removeAll(keepingCapacity: true)
        lock.unlock()
        return drained
    }
}
