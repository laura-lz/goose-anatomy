import CoreMotion
import Foundation
import HealthKit
import WatchConnectivity

@MainActor
final class MotionRecorder: NSObject, ObservableObject {
    @Published var selectedLabel: FingerLabel = .baseline
    @Published private(set) var isRecording = false
    @Published private(set) var completedTrials = 0
    @Published private(set) var sampleCount = 0
    @Published private(set) var measuredSampleRate = 0.0
    @Published private(set) var status = "Ready"
    @Published private(set) var currentTrialDescription = "None"

    private let sensorManager = CMBatchedSensorManager()
    private let csvStore = CSVStore()
    private let exporter = WatchConnectivityExporter()
    private let healthStore = HKHealthStore()

    private var workoutSession: HKWorkoutSession?
    private var motionTask: Task<Void, Never>?
    private var activeTrial: ActiveTrial?
    private var nextTrialID = 1
    private var firstSampleWallTime: Date?
    private var firstSampleIndex = 0

    // Kept false for M1. Enable only for a later raw-accel/tap experiment with a separate schema.
    private let captureRawAccelerometer = false

    var csvURL: URL {
        csvStore.fileURL
    }

    func prepare() async {
        await csvStore.ensureHeader()
        sampleCount = await csvStore.rowCount()
        completedTrials = max(0, nextTrialID - 1)
        exporter.activate()

        do {
            try await requestHealthAuthorization()
            status = CMBatchedSensorManager.isDeviceMotionSupported ? "Ready" : "Batched device motion is not supported on this watch"
        } catch {
            status = "Health authorization failed: \(error.localizedDescription)"
        }
    }

    func startTrial() {
        guard !isRecording else { return }
        guard CMBatchedSensorManager.isDeviceMotionSupported else {
            status = "Requires Apple Watch Series 8 / Ultra 2+, watchOS 10+"
            return
        }

        do {
            try startWorkout()
        } catch {
            status = "Workout start failed: \(error.localizedDescription)"
            return
        }

        let trial = ActiveTrial(id: nextTrialID, label: selectedLabel.rawValue)
        activeTrial = trial
        isRecording = true
        currentTrialDescription = "#\(trial.id) \(selectedLabel.displayName)"
        status = "Recording \(currentTrialDescription)"
        firstSampleWallTime = nil
        firstSampleIndex = sampleCount

        motionTask = Task { [weak self] in
            guard let self else { return }
            do {
                for try await batch in sensorManager.deviceMotionUpdates() {
                    if Task.isCancelled { break }
                    await ingest(batch)
                }
            } catch {
                await MainActor.run {
                    self.status = "Motion stream failed: \(error.localizedDescription)"
                    self.stopTrial()
                }
            }
        }

        if captureRawAccelerometer {
            status = "Raw accel flag is enabled, but M1 CSV still records device motion only"
        }
    }

    func stopTrial() {
        guard isRecording else { return }
        motionTask?.cancel()
        motionTask = nil
        sensorManager.stopDeviceMotionUpdates()
        workoutSession?.end()
        workoutSession = nil

        isRecording = false
        completedTrials += 1
        nextTrialID += 1
        activeTrial = nil
        currentTrialDescription = "None"
        updateMeasuredRate()
        status = "Stopped. CSV rows: \(sampleCount)"
    }

    func exportCSV() {
        guard !isRecording else { return }
        exporter.transfer(file: csvURL) { [weak self] message in
            Task { @MainActor in
                self?.status = message
            }
        }
    }

    private func ingest(_ batch: [CMDeviceMotion]) async {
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
                gravity: sample.gravity,
                rotationRate: sample.rotationRate,
                userAcceleration: sample.userAcceleration
            )
        }

        await csvStore.append(rows)
        sampleCount += rows.count
        if firstSampleWallTime == nil {
            firstSampleWallTime = Date()
        }
        updateMeasuredRate()
    }

    private func updateMeasuredRate() {
        guard let firstSampleWallTime else {
            measuredSampleRate = 0
            return
        }

        let elapsed = Date().timeIntervalSince(firstSampleWallTime)
        let trialSamples = sampleCount - firstSampleIndex
        measuredSampleRate = elapsed > 0 ? Double(trialSamples) / elapsed : 0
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
}

extension MotionRecorder: HKWorkoutSessionDelegate {
    nonisolated func workoutSession(_ workoutSession: HKWorkoutSession, didChangeTo toState: HKWorkoutSessionState, from fromState: HKWorkoutSessionState, date: Date) {}

    nonisolated func workoutSession(_ workoutSession: HKWorkoutSession, didFailWithError error: Error) {
        Task { @MainActor in
            status = "Workout failed: \(error.localizedDescription)"
            stopTrial()
        }
    }
}

private struct ActiveTrial {
    let id: Int
    let label: String
    var startTimestamp: TimeInterval?
}
