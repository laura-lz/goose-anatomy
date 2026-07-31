import WatchKit

enum HapticProbeType: String, CaseIterable, Identifiable {
    case click
    case start
    case stop
    case success
    case failure
    case retry
    case notification
    case directionUp
    case directionDown
    case navigationLeftTurn
    case navigationRightTurn
    case navigationGenericManeuver
    case underwaterDepthPrompt
    case underwaterDepthCriticalPrompt

    var id: String { rawValue }

    static let myotonometryCases: [HapticProbeType] = [
        .click, .start, .stop, .success, .failure,
        .retry, .notification, .directionUp, .directionDown,
    ]

    var displayName: String {
        switch self {
        case .directionUp: "Direction up"
        case .directionDown: "Direction down"
        case .navigationLeftTurn: "Left turn"
        case .navigationRightTurn: "Right turn"
        case .navigationGenericManeuver: "Navigation"
        case .underwaterDepthPrompt: "Depth prompt"
        case .underwaterDepthCriticalPrompt: "Critical depth"
        default: rawValue.capitalized
        }
    }

    var watchType: WKHapticType {
        switch self {
        case .click: .click
        case .start: .start
        case .stop: .stop
        case .success: .success
        case .failure: .failure
        case .retry: .retry
        case .notification: .notification
        case .directionUp: .directionUp
        case .directionDown: .directionDown
        case .navigationLeftTurn: .navigationLeftTurn
        case .navigationRightTurn: .navigationRightTurn
        case .navigationGenericManeuver: .navigationGenericManeuver
        case .underwaterDepthPrompt: .underwaterDepthPrompt
        case .underwaterDepthCriticalPrompt: .underwaterDepthCriticalPrompt
        }
    }
}
