import Accelerate
import Foundation

struct AcousticGateMetrics: Sendable {
    let frameIndex: Int
    let peakBin: Int
    let peakMagnitude: Double
    let snrDB: Double
    let jitterBins: Double
    let peakTrendDB: Double
    let differentialEnergy: Double
    let differentialProfile: [Double]
}

struct AcousticGateSummary: Sendable {
    let frameCount: Int
    let medianPeakBin: Double
    let medianPeakMagnitude: Double
    let medianSNRDB: Double
    let jitterBins: Double
    let twoSecondTrendDB: Double
    let medianDifferentialEnergy: Double
    let csv: String
}

final class AcousticGateProcessor: @unchecked Sendable {
    private static let reflectionBinRange = 14..<57
    private let frameLength: Int
    private let reference: [Float]
    private let referenceEnergy: Double
    private let twoSecondFrameIndex: Int
    private let stableBaselineFrames: Range<Int>
    private let queue = DispatchQueue(label: "WatchGestures.acoustic-gate", qos: .userInitiated)
    private let onMetrics: @MainActor @Sendable (AcousticGateMetrics) -> Void

    private var pending: [Float] = []
    private var previousAlignedProfile: [Double]?
    private var frameResults: [AcousticGateMetrics] = []
    private var unwrappedPeaks: [Double] = []
    private var initialMagnitudes: [Double] = []

    init(
        reference: [Float],
        sampleRate: Double,
        onMetrics: @escaping @MainActor @Sendable (AcousticGateMetrics) -> Void
    ) {
        self.reference = reference
        frameLength = reference.count
        let framesPerSecond = sampleRate / Double(reference.count)
        twoSecondFrameIndex = max(0, Int((2 * framesPerSecond).rounded()) - 1)
        let baselineStart = Int((0.3 * framesPerSecond).rounded())
        let baselineEnd = Int((0.9 * framesPerSecond).rounded())
        stableBaselineFrames = baselineStart..<baselineEnd
        referenceEnergy = max(reference.reduce(0.0) { $0 + Double($1 * $1) }, 1e-12)
        self.onMetrics = onMetrics
        pending.reserveCapacity(reference.count * 3)
    }

    func append(_ samples: [Float]) {
        queue.async { [self] in
            pending.append(contentsOf: samples)
            while pending.count >= frameLength {
                let frame = Array(pending.prefix(frameLength))
                pending.removeFirst(frameLength)
                process(frame)
            }
        }
    }

    func finish() -> AcousticGateSummary {
        queue.sync {
            let peakBins = frameResults.map { Double($0.peakBin) }
            let magnitudes = frameResults.map(\.peakMagnitude)
            let snrs = frameResults.map(\.snrDB)
            let differentials = frameResults.dropFirst().map(\.differentialEnergy)
            let twoSecondFrame = min(max(0, frameResults.count - 1), twoSecondFrameIndex)
            let twoSecondTrend = frameResults.isEmpty ? 0 : frameResults[twoSecondFrame].peakTrendDB
            let csvRows = frameResults.map { result in
                [
                    "\(result.frameIndex)",
                    "\(result.peakBin)",
                    Self.format(result.peakMagnitude),
                    Self.format(result.snrDB),
                    Self.format(result.jitterBins),
                    Self.format(result.peakTrendDB),
                    Self.format(result.differentialEnergy),
                ].joined(separator: ",")
            }
            let header = "frame,peak_bin,peak_magnitude,snr_db,jitter_bins,peak_trend_db,differential_energy\n"
            return AcousticGateSummary(
                frameCount: frameResults.count,
                medianPeakBin: Self.median(peakBins),
                medianPeakMagnitude: Self.median(magnitudes),
                medianSNRDB: Self.median(snrs),
                jitterBins: Self.standardDeviation(Array(unwrappedPeaks.suffix(100))),
                twoSecondTrendDB: twoSecondTrend,
                medianDifferentialEnergy: Self.median(Array(differentials)),
                csv: header + csvRows.joined(separator: "\n") + "\n"
            )
        }
    }

    private func process(_ frame: [Float]) {
        let mean = frame.reduce(0.0) { $0 + Double($1) } / Double(frameLength)
        let centered = frame.map { Float(Double($0) - mean) }
        let extended = centered + centered
        var correlation = [Float](repeating: 0, count: frameLength)
        extended.withUnsafeBufferPointer { signal in
            reference.withUnsafeBufferPointer { kernel in
                correlation.withUnsafeMutableBufferPointer { result in
                    vDSP_conv(
                        signal.baseAddress!, 1,
                        kernel.baseAddress!, 1,
                        result.baseAddress!, 1,
                        vDSP_Length(frameLength),
                        vDSP_Length(frameLength)
                    )
                }
            }
        }
        let profile = correlation.map { Double($0) / referenceEnergy }

        let peakBin = profile.indices.max { abs(profile[$0]) < abs(profile[$1]) } ?? 0
        let peakMagnitude = abs(profile[peakBin])
        let noiseValues = profile.indices.compactMap { index -> Double? in
            let circularDistance = min(
                abs(index - peakBin),
                frameLength - abs(index - peakBin)
            )
            return circularDistance > 8 ? profile[index] : nil
        }
        let noiseRMS = sqrt(noiseValues.reduce(0.0) { $0 + $1 * $1 } / Double(max(1, noiseValues.count)))
        let snrDB = 20 * log10((peakMagnitude + 1e-12) / (noiseRMS + 1e-12))

        let previousUnwrapped = unwrappedPeaks.last ?? Double(peakBin)
        let candidates = [
            Double(peakBin - frameLength),
            Double(peakBin),
            Double(peakBin + frameLength),
        ]
        let unwrapped = candidates.min { abs($0 - previousUnwrapped) < abs($1 - previousUnwrapped) }
            ?? Double(peakBin)
        unwrappedPeaks.append(unwrapped)

        let alignedProfile = (0..<60).map { offset in
            profile[(peakBin + offset) % frameLength]
        }
        let differentialEnergy: Double
        let differentialProfile: [Double]
        if let previousAlignedProfile {
            differentialProfile = zip(alignedProfile, previousAlignedProfile).map { $0 - $1 }
            let reflectionValues = Self.reflectionBinRange.map { differentialProfile[$0] }
            differentialEnergy = sqrt(
                reflectionValues.reduce(0.0) { $0 + $1 * $1 }
                    / Double(reflectionValues.count)
            )
        } else {
            differentialEnergy = 0
            differentialProfile = [Double](repeating: 0, count: 60)
        }
        previousAlignedProfile = alignedProfile

        if stableBaselineFrames.contains(frameResults.count) {
            initialMagnitudes.append(peakMagnitude)
        }
        let trendDB: Double
        if initialMagnitudes.isEmpty {
            trendDB = 0
        } else {
            let baseline = max(Self.median(initialMagnitudes), 1e-12)
            trendDB = 20 * log10((peakMagnitude + 1e-12) / baseline)
        }
        let metrics = AcousticGateMetrics(
            frameIndex: frameResults.count,
            peakBin: peakBin,
            peakMagnitude: peakMagnitude,
            snrDB: snrDB,
            jitterBins: Self.standardDeviation(Array(unwrappedPeaks.suffix(100))),
            peakTrendDB: trendDB,
            differentialEnergy: differentialEnergy,
            differentialProfile: differentialProfile
        )
        frameResults.append(metrics)

        if metrics.frameIndex.isMultiple(of: 4) {
            Task { @MainActor in
                onMetrics(metrics)
            }
        }
    }

    private static func median(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let middle = sorted.count / 2
        return sorted.count.isMultiple(of: 2)
            ? (sorted[middle - 1] + sorted[middle]) / 2
            : sorted[middle]
    }

    private static func standardDeviation(_ values: [Double]) -> Double {
        guard values.count > 1 else { return 0 }
        let mean = values.reduce(0, +) / Double(values.count)
        return sqrt(values.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(values.count - 1))
    }

    private static func format(_ value: Double) -> String {
        String(format: "%.9f", value)
    }
}
