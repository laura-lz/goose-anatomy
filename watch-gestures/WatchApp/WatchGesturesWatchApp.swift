import SwiftUI

@main
struct WatchGesturesWatchApp: App {
    @StateObject private var recorder = MotionRecorder()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(recorder)
        }
    }
}
