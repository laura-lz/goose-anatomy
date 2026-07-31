# Native Xcode Migration

Use this when the XcodeGen project builds the iPhone host but the embedded watch app says "This app could not be installed at this time."

The likely issue is project shape: Xcode's watchOS template uses the native watch product type `com.apple.product-type.application.watchapp2`, while the XcodeGen project can only build reliably with a generic app product type. The generic target can compile, but may be rejected by watch installation.

## 1. Create A Blank Native Project

In Xcode:

1. File -> New -> Project.
2. Choose `watchOS -> App`.
3. Product Name: `WatchGesturesNative`.
4. Interface: SwiftUI.
5. Language: Swift.
6. Choose `Watch App with New Companion iOS App`.
7. Use your development team and automatic signing.
8. Bundle IDs can be fresh, for example:
   - iPhone: `com.laurazhang.watchgestures.native20260728`
   - Watch: `com.laurazhang.watchgestures.native20260728.watchkitapp`

Before copying any code, build/run the blank native project and install the blank watch app from the iPhone Watch app.

If the blank native watch app does not install, stop here: the issue is still device/signing/install state, not this app's code.

## 2. Move In The iPhone Host

In the native iPhone target, replace the default Swift files with:

- `iOSHost/WatchGesturesApp.swift`
- `iOSHost/ContentView.swift`
- `iOSHost/PhoneTransferReceiver.swift`

Also add:

- `iOSHost/Assets.xcassets`

Copy the iPhone plist settings from `iOSHost/Info.plist`, especially:

- `CFBundleDisplayName`
- `UILaunchScreen`
- `UIRequiresFullScreen`
- `UIApplicationSceneManifest`

## 3. Move In The Watch App

In the native watch target, replace the default Swift files with:

- `WatchApp/WatchGesturesWatchApp.swift`
- `WatchApp/ContentView.swift`
- `WatchApp/CSVStore.swift`
- `WatchApp/FingerLabel.swift`
- `WatchApp/MotionRecorder.swift`
- `WatchApp/WatchConnectivityExporter.swift`

Also add:

- `WatchApp/Assets.xcassets`

Copy the watch plist settings from `WatchApp/Info.plist`, especially:

- `WKApplication = YES`
- `WKCompanionAppBundleIdentifier = <iPhone bundle id>`
- `NSMotionUsageDescription`
- `NSHealthShareUsageDescription`
- `NSHealthUpdateUsageDescription`

## 4. HealthKit Capability

First try installing the watch app without HealthKit. Once install works, re-enable the M1 capture requirements:

1. Watch target -> Signing & Capabilities -> add HealthKit.
2. Watch target -> Background Modes -> enable workout processing if Xcode exposes it.
3. Ensure the watch target entitlements include HealthKit, equivalent to `WatchApp/WatchGesturesWatchApp.entitlements`.
4. Ensure the watch plist includes:

```xml
<key>WKBackgroundModes</key>
<array>
  <string>workout-processing</string>
</array>
```

## 5. Expected Runtime Permissions

On first run, grant:

- Motion permission.
- Health/workout permission.

The app should then be able to start an `HKWorkoutSession`, stream batched `CMBatchedSensorManager.deviceMotionUpdates()`, and export CSV via `WCSession.transferFile`.
