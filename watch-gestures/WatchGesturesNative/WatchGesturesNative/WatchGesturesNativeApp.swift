//
//  WatchGesturesNativeApp.swift
//  WatchGesturesNative
//
//  Created by Laura Zhang on 7/28/26.
//

import SwiftUI

@main
struct WatchGesturesNativeApp: App {
    @StateObject private var receiver = PhoneTransferReceiver()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(receiver)
        }
    }
}
