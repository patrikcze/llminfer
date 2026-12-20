// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "llminfer-mlx-worker",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .executable(name: "llminfer-mlx-worker", targets: ["llminfer-mlx-worker"])
    ],
    dependencies: [
        // Pinned to verified upstream releases
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.33.1"),
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", exact: "3.33.0"),
        .package(url: "https://github.com/huggingface/swift-transformers", exact: "1.4.0")
    ],
    targets: [
        .executableTarget(
            name: "llminfer-mlx-worker",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXVLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXGuidedGeneration", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers")
            ],
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        )
    ]
)
