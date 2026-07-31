import SwiftUI

@main
struct WatchGesturesApp: App {
    @StateObject private var receiver = PhoneTransferReceiver()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(receiver)
        }
    }
}
