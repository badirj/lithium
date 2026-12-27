// swift-tools-version: 5.9
import PackageDescription

// liblithium.a comes from `cargo build -p lithium-ffi --release`. Pass its directory to the linker:
//   swift build -Xlinker -L../../target/release
let package = Package(
    name: "Lithium",
    platforms: [.macOS(.v13), .iOS(.v16)],
    products: [.library(name: "Lithium", targets: ["Lithium"])],
    targets: [
        .target(name: "CLithium"),
        .target(
            name: "Lithium",
            dependencies: ["CLithium"],
            linkerSettings: [
                .linkedLibrary("lithium"),
                .linkedLibrary("c++"),
                .linkedFramework("Accelerate"),
                .linkedFramework("Foundation"),
                .linkedFramework("Metal"),
                .linkedFramework("MetalKit"),
                .linkedFramework("Security"),
            ]
        ),
        .testTarget(name: "LithiumTests", dependencies: ["Lithium"]),
    ]
)
