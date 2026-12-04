// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal

extension MTLCompileOptions {
    /// Raises the shader language to Metal 3.1, the language of the package's oldest platforms
    /// (macOS 14, iOS 17), when it is older; a newer version is kept.
    ///
    /// The default language version follows the SDK the process's executable was linked against,
    /// not this library's: a host linked against an older SDK (python.org's Python links against
    /// the macOS 12.1 SDK) defaults to Metal 2.4, which lacks functions the shaders call, such as
    /// `nextafter`.
    package func requireMetal31() {
        if languageVersion.rawValue < MTLLanguageVersion.version3_1.rawValue {
            languageVersion = .version3_1
        }
    }
}
