import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

let sizes = [40, 48, 55, 58, 60, 76, 80, 83, 87, 88, 100, 108, 120, 152, 167, 172, 180, 196, 216, 1024]
let roots = [
    "iOSHost/Assets.xcassets/AppIcon.appiconset",
    "WatchApp/Assets.xcassets/AppIcon.appiconset"
]

func makeIcon(size: Int, url: URL) {
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    guard let context = CGContext(
        data: nil,
        width: size,
        height: size,
        bitsPerComponent: 8,
        bytesPerRow: size * 4,
        space: colorSpace,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ) else {
        fatalError("Unable to create context for \(size)")
    }

    let rect = CGRect(x: 0, y: 0, width: size, height: size)
    context.setFillColor(CGColor(red: 0.06, green: 0.09, blue: 0.12, alpha: 1))
    context.fill(rect)

    context.setFillColor(CGColor(red: 0.18, green: 0.75, blue: 0.44, alpha: 1))
    context.fillEllipse(in: rect.insetBy(dx: CGFloat(size) * 0.18, dy: CGFloat(size) * 0.18))

    context.setStrokeColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
    context.setLineWidth(max(4, CGFloat(size) * 0.055))
    context.setLineCap(.round)
    context.move(to: CGPoint(x: CGFloat(size) * 0.28, y: CGFloat(size) * 0.47))
    context.addCurve(
        to: CGPoint(x: CGFloat(size) * 0.72, y: CGFloat(size) * 0.53),
        control1: CGPoint(x: CGFloat(size) * 0.42, y: CGFloat(size) * 0.25),
        control2: CGPoint(x: CGFloat(size) * 0.60, y: CGFloat(size) * 0.27)
    )
    context.strokePath()

    guard let image = context.makeImage(),
          let destination = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
        fatalError("Unable to create PNG for \(url.path)")
    }

    CGImageDestinationAddImage(destination, image, nil)
    guard CGImageDestinationFinalize(destination) else {
        fatalError("Unable to finalize PNG for \(url.path)")
    }
}

for root in roots {
    let rootURL = URL(fileURLWithPath: root)
    try FileManager.default.createDirectory(at: rootURL, withIntermediateDirectories: true)
    for size in sizes {
        makeIcon(size: size, url: rootURL.appendingPathComponent("icon-\(size).png"))
    }
}
