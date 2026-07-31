import Foundation

actor TrialManifestStore {
    let fileURL: URL

    private var writeHandle: FileHandle?

    init() {
        let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        fileURL = documents.appendingPathComponent("watch_gesture_trial_manifest.jsonl")
    }

    func ensureFile() {
        guard !FileManager.default.fileExists(atPath: fileURL.path) else { return }
        FileManager.default.createFile(atPath: fileURL.path, contents: nil)
    }

    func append(_ entry: TrialManifestEntry) {
        ensureFile()

        do {
            if writeHandle == nil {
                let handle = try FileHandle(forWritingTo: fileURL)
                try handle.seekToEnd()
                writeHandle = handle
            }

            let object: [String: Any] = [
                "schema": entry.schema,
                "session_id": entry.sessionID,
                "trial": entry.trial,
                "label": entry.label,
                "kind": entry.kind,
                "clock_anchor": [
                    "wall_unix_ns": entry.clockAnchor.wallUnixNS,
                    "uptime_s": entry.clockAnchor.uptimeSeconds,
                ],
                "button_start_unix_ns": entry.buttonStartUnixNS,
                "button_stop_unix_ns": entry.buttonStopUnixNS,
                "first_motion_timestamp_s": entry.firstMotionTimestamp,
                "last_motion_timestamp_s": entry.lastMotionTimestamp,
                "sample_count": entry.sampleCount,
                "sample_rate_hz": entry.sampleRateHz,
                "capture_mode": entry.captureMode,
                "device": [
                    "model": entry.deviceMetadata.model,
                    "localized_model": entry.deviceMetadata.localizedModel,
                    "hardware_identifier": entry.deviceMetadata.hardwareIdentifier,
                    "system_version": entry.deviceMetadata.systemVersion,
                    "system_version_detail": entry.deviceMetadata.systemVersionDetail,
                    "battery_level": entry.deviceMetadata.batteryLevel,
                    "thermal_state": entry.deviceMetadata.thermalState,
                ],
            ]
            var mutableObject = object
            if let probe = entry.probeMetrics {
                var probeObject: [String: Any] = [
                    "stream": probe.stream,
                    "accelerometer_supported": probe.accelerometerSupported,
                    "device_motion_supported": probe.deviceMotionSupported,
                    "authorization_status": probe.authorizationStatus,
                    "workout_active": probe.workoutActive,
                    "batch_count": probe.batchCount,
                    "mean_samples_per_batch": probe.meanSamplesPerBatch,
                    "mean_delivery_interval_s": probe.meanDeliveryIntervalSeconds,
                ]
                if let runtimeError = probe.runtimeError {
                    probeObject["runtime_error"] = runtimeError
                }
                mutableObject["probe_metrics"] = probeObject
            }
            if let experiment = entry.experimentMetadata {
                var experimentObject: [String: Any] = [
                    "protocol": experiment.protocolName,
                    "strap_tension": experiment.strapTension,
                ]
                if let effortLevel = experiment.effortLevel {
                    experimentObject["effort_level"] = effortLevel
                }
                if let eventClass = experiment.eventClass {
                    experimentObject["event_class"] = eventClass
                }
                if let targetForcePercent = experiment.targetForcePercent {
                    experimentObject["target_force_percent_mvc"] = targetForcePercent
                }
                if let speakerAmplitude = experiment.speakerAmplitude {
                    experimentObject["speaker_amplitude"] = speakerAmplitude
                }
                if let speakerFrequenciesHz = experiment.speakerFrequenciesHz {
                    experimentObject["speaker_frequencies_hz"] = speakerFrequenciesHz
                }
                if let speakerOutputSampleRateHz = experiment.speakerOutputSampleRateHz {
                    experimentObject["speaker_output_sample_rate_hz"] = speakerOutputSampleRateHz
                }
                if let speakerOutputRoute = experiment.speakerOutputRoute {
                    experimentObject["speaker_output_route"] = speakerOutputRoute
                }
                if let speakerSystemOutputVolume = experiment.speakerSystemOutputVolume {
                    experimentObject["speaker_system_output_volume"] = speakerSystemOutputVolume
                }
                if let hapticType = experiment.hapticType {
                    experimentObject["haptic_type"] = hapticType
                }
                if let impulseCount = experiment.impulseCount {
                    experimentObject["impulse_count"] = impulseCount
                }
                if let impulseIntervalSeconds = experiment.impulseIntervalSeconds {
                    experimentObject["impulse_interval_s"] = impulseIntervalSeconds
                }
                mutableObject["experiment"] = experimentObject
            }
            var data = try JSONSerialization.data(withJSONObject: mutableObject, options: [.sortedKeys])
            data.append(0x0A)
            try writeHandle?.write(contentsOf: data)
        } catch {
            try? writeHandle?.close()
            writeHandle = nil
        }
    }

    func flush() {
        try? writeHandle?.synchronize()
        try? writeHandle?.close()
        writeHandle = nil
    }

    func reset() {
        flush()
        try? Data().write(to: fileURL, options: .atomic)
    }

    func summary() -> TrialManifestSummary {
        guard
            let data = try? Data(contentsOf: fileURL),
            let text = String(data: data, encoding: .utf8)
        else {
            return TrialManifestSummary(trialCount: 0, maxTrialID: 0)
        }
        let trialIDs = Set(text.split(separator: "\n").compactMap { line -> Int? in
            guard
                let lineData = String(line).data(using: .utf8),
                let object = try? JSONSerialization.jsonObject(with: lineData) as? [String: Any]
            else { return nil }
            return object["trial"] as? Int
        })
        return TrialManifestSummary(trialCount: trialIDs.count, maxTrialID: trialIDs.max() ?? 0)
    }
}

struct ClockAnchor: Sendable {
    let wallUnixNS: Int64
    let uptimeSeconds: TimeInterval

    static func capture() -> ClockAnchor {
        let before = ProcessInfo.processInfo.systemUptime
        let wallUnixNS = Int64((Date().timeIntervalSince1970 * 1_000_000_000).rounded())
        let after = ProcessInfo.processInfo.systemUptime
        return ClockAnchor(wallUnixNS: wallUnixNS, uptimeSeconds: (before + after) / 2)
    }

}

struct TrialManifestEntry: Sendable {
    let schema: String
    let sessionID: String
    let trial: Int
    let label: String
    let kind: String
    let clockAnchor: ClockAnchor
    let buttonStartUnixNS: Int64
    let buttonStopUnixNS: Int64
    let firstMotionTimestamp: TimeInterval
    let lastMotionTimestamp: TimeInterval
    let sampleCount: Int
    let sampleRateHz: Double
    let captureMode: String
    let deviceMetadata: WatchDeviceMetadata
    let probeMetrics: ProbeMetrics?
    let experimentMetadata: ExperimentMetadata?

}

struct ExperimentMetadata: Sendable {
    let protocolName: String
    let effortLevel: String?
    let eventClass: String?
    let targetForcePercent: Int?
    let strapTension: String
    let speakerAmplitude: Double?
    let speakerFrequenciesHz: [Double]?
    var speakerOutputSampleRateHz: Double?
    var speakerOutputRoute: String?
    var speakerSystemOutputVolume: Float?
    let hapticType: String?
    let impulseCount: Int?
    let impulseIntervalSeconds: Double?

    init(
        protocolName: String,
        effortLevel: String?,
        eventClass: String?,
        targetForcePercent: Int?,
        strapTension: String,
        speakerAmplitude: Double?,
        speakerFrequenciesHz: [Double]?,
        speakerOutputSampleRateHz: Double?,
        speakerOutputRoute: String?,
        speakerSystemOutputVolume: Float?,
        hapticType: String? = nil,
        impulseCount: Int? = nil,
        impulseIntervalSeconds: Double? = nil
    ) {
        self.protocolName = protocolName
        self.effortLevel = effortLevel
        self.eventClass = eventClass
        self.targetForcePercent = targetForcePercent
        self.strapTension = strapTension
        self.speakerAmplitude = speakerAmplitude
        self.speakerFrequenciesHz = speakerFrequenciesHz
        self.speakerOutputSampleRateHz = speakerOutputSampleRateHz
        self.speakerOutputRoute = speakerOutputRoute
        self.speakerSystemOutputVolume = speakerSystemOutputVolume
        self.hapticType = hapticType
        self.impulseCount = impulseCount
        self.impulseIntervalSeconds = impulseIntervalSeconds
    }
}

struct ProbeMetrics: Sendable {
    let stream: String
    let accelerometerSupported: Bool
    let deviceMotionSupported: Bool
    let authorizationStatus: String
    let workoutActive: Bool
    let batchCount: Int
    let meanSamplesPerBatch: Double
    let meanDeliveryIntervalSeconds: Double
    let runtimeError: String?
}

struct TrialManifestSummary: Sendable {
    let trialCount: Int
    let maxTrialID: Int
}

struct WatchDeviceMetadata: Sendable {
    let model: String
    let localizedModel: String
    let hardwareIdentifier: String
    let systemVersion: String
    let systemVersionDetail: String
    let batteryLevel: Float
    let thermalState: String
}
