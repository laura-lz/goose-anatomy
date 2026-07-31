import Foundation

enum FingerLabel: String, CaseIterable, Identifiable {
    case baseline
    case thumb
    case index
    case middle
    case ring
    case pinky

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .baseline: "Baseline"
        case .thumb: "Thumb"
        case .index: "Index"
        case .middle: "Middle"
        case .ring: "Ring"
        case .pinky: "Pinky"
        }
    }
}
