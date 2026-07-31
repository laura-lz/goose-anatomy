import CoreMotion
import Foundation

@MainActor
final class CadenceMotionCapture {
    private let manager = CMMotionManager()
    private var samplingTask: Task<Void, Never>?
    private var samples: [CadenceMotionSample] = []
    private var lastDeviceTimestamp = -Double.infinity

    private(set) var available = false

    func start() {
        samples.removeAll(keepingCapacity: true)
        lastDeviceTimestamp = -Double.infinity
        available = manager.isDeviceMotionAvailable
        guard available else { return }

        manager.deviceMotionUpdateInterval = 1.0 / 100.0
        manager.startDeviceMotionUpdates()
        samplingTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                self?.appendLatestSample()
                try? await Task.sleep(for: .milliseconds(5))
            }
        }
    }

    func stop() async -> String {
        samplingTask?.cancel()
        await samplingTask?.value
        samplingTask = nil
        appendLatestSample()
        manager.stopDeviceMotionUpdates()
        return csv
    }

    private func appendLatestSample() {
        guard let motion = manager.deviceMotion, motion.timestamp > lastDeviceTimestamp else { return }
        lastDeviceTimestamp = motion.timestamp
        samples.append(CadenceMotionSample(motion))
    }

    private var csv: String {
        let header = "t,device_timestamp,qx,qy,qz,qw,gravx,gravy,gravz,rrx,rry,rrz,uax,uay,uaz\n"
        guard let firstTimestamp = samples.first?.deviceTimestamp else { return header }
        let rows = samples.map { sample in
            [
                Self.format(sample.deviceTimestamp - firstTimestamp),
                Self.format(sample.deviceTimestamp),
                Self.format(sample.qx),
                Self.format(sample.qy),
                Self.format(sample.qz),
                Self.format(sample.qw),
                Self.format(sample.gravx),
                Self.format(sample.gravy),
                Self.format(sample.gravz),
                Self.format(sample.rrx),
                Self.format(sample.rry),
                Self.format(sample.rrz),
                Self.format(sample.uax),
                Self.format(sample.uay),
                Self.format(sample.uaz),
            ].joined(separator: ",")
        }
        return header + rows.joined(separator: "\n") + "\n"
    }

    private static func format(_ value: Double) -> String {
        String(format: "%.9f", value)
    }
}

private struct CadenceMotionSample {
    let deviceTimestamp: Double
    let qx: Double
    let qy: Double
    let qz: Double
    let qw: Double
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
        deviceTimestamp = motion.timestamp
        qx = motion.attitude.quaternion.x
        qy = motion.attitude.quaternion.y
        qz = motion.attitude.quaternion.z
        qw = motion.attitude.quaternion.w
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
