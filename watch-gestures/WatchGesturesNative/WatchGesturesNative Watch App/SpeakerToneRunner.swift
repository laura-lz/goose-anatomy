import AVFAudio
import Foundation

struct SpeakerToneMarker: Sendable {
    let frequency: Double
    let amplitude: Double
    let outputSampleRate: Double
    let timestamp: TimeInterval
    let isStart: Bool
}

struct SpeakerToneResult: Sendable {
    let outputSampleRate: Double
    let outputRoute: String
    let systemOutputVolume: Float
}

@MainActor
final class SpeakerToneRunner {
    private var engine: AVAudioEngine?
    private var player: AVAudioPlayerNode?

    func run(
        frequencies: [Double],
        toneDuration: Double,
        amplitude: Double,
        marker: @escaping @MainActor (SpeakerToneMarker) -> Void
    ) async throws -> SpeakerToneResult {
        guard !frequencies.isEmpty, toneDuration > 0 else {
            throw SpeakerToneError.invalidConfiguration
        }

        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.playback, mode: .default, options: [])
        try session.setActive(true)

        let engine = AVAudioEngine()
        let player = AVAudioPlayerNode()
        engine.attach(player)
        let outputFormat = engine.mainMixerNode.outputFormat(forBus: 0)
        guard
            outputFormat.sampleRate > 0,
            let signalFormat = AVAudioFormat(
                standardFormatWithSampleRate: outputFormat.sampleRate,
                channels: 1
            )
        else {
            try? session.setActive(false)
            throw SpeakerToneError.noAudioRoute
        }
        engine.connect(player, to: engine.mainMixerNode, format: signalFormat)
        engine.prepare()
        try engine.start()
        self.engine = engine
        self.player = player

        do {
            for frequency in frequencies {
                try Task.checkCancellation()
                let buffer = try Self.makeToneBuffer(
                    format: signalFormat,
                    frequency: frequency,
                    duration: toneDuration,
                    amplitude: amplitude
                )
                marker(
                    SpeakerToneMarker(
                        frequency: frequency,
                        amplitude: amplitude,
                        outputSampleRate: outputFormat.sampleRate,
                        timestamp: ProcessInfo.processInfo.systemUptime,
                        isStart: true
                    )
                )
                player.scheduleBuffer(buffer, at: nil, options: [], completionHandler: nil)
                player.play()
                try await Task.sleep(for: .seconds(toneDuration))
                player.stop()
                marker(
                    SpeakerToneMarker(
                        frequency: frequency,
                        amplitude: amplitude,
                        outputSampleRate: outputFormat.sampleRate,
                        timestamp: ProcessInfo.processInfo.systemUptime,
                        isStart: false
                    )
                )
                try await Task.sleep(for: .milliseconds(500))
            }
        } catch {
            stop()
            try? session.setActive(false)
            throw error
        }

        let outputRoute = session.currentRoute.outputs.map { $0.portType.rawValue }.joined(separator: ",")
        let systemOutputVolume = session.outputVolume
        stop()
        try? session.setActive(false)
        return SpeakerToneResult(
            outputSampleRate: outputFormat.sampleRate,
            outputRoute: outputRoute,
            systemOutputVolume: systemOutputVolume
        )
    }

    func stop() {
        player?.stop()
        engine?.stop()
        player = nil
        engine = nil
    }

    private static func makeToneBuffer(
        format: AVAudioFormat,
        frequency: Double,
        duration: Double,
        amplitude: Double
    ) throws -> AVAudioPCMBuffer {
        let sampleRate = format.sampleRate
        guard frequency > 0, frequency < sampleRate / 2 else {
            throw SpeakerToneError.frequencyExceedsNyquist
        }
        let frameCount = AVAudioFrameCount((sampleRate * duration).rounded())
        guard
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount),
            let samples = buffer.floatChannelData?[0]
        else {
            throw SpeakerToneError.bufferAllocationFailed
        }

        buffer.frameLength = frameCount
        let fadeFrames = max(1, Int((sampleRate * 0.02).rounded()))
        for index in 0..<Int(frameCount) {
            let fadeIn = min(1, Double(index) / Double(fadeFrames))
            let fadeOut = min(1, Double(Int(frameCount) - index - 1) / Double(fadeFrames))
            let envelope = max(0, min(fadeIn, fadeOut))
            let phase = 2 * Double.pi * frequency * Double(index) / sampleRate
            samples[index] = Float(amplitude * envelope * sin(phase))
        }
        return buffer
    }
}

private enum SpeakerToneError: LocalizedError {
    case invalidConfiguration
    case noAudioRoute
    case frequencyExceedsNyquist
    case bufferAllocationFailed

    var errorDescription: String? {
        switch self {
        case .invalidConfiguration: "Speaker probe configuration is invalid"
        case .noAudioRoute: "No Watch speaker output route is available"
        case .frequencyExceedsNyquist: "A requested tone exceeds the output Nyquist frequency"
        case .bufferAllocationFailed: "Could not allocate the speaker tone buffer"
        }
    }
}
