//
//  WatchGesturesNativeApp.swift
//  WatchGesturesNative Watch App
//
//  Created by Laura Zhang on 7/28/26.
//

import SwiftUI

@main
struct WatchGesturesNative_Watch_AppApp: App {
    @StateObject private var recorder = MotionRecorder()
    @StateObject private var audioProbe = AudioProbeRunner()

    var body: some Scene {
        WindowGroup {
            NavigationStack {
                ContentView()
                    .environmentObject(recorder)
                    .environmentObject(audioProbe)
            }
        }
    }
}
