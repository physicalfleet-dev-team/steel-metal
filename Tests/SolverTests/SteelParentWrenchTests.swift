// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import Scene
import XCTest
@testable import Solver

/// Newton's `body_parent_f` on the serial solver: analytic loads of static chains and a lever resting
/// on the ground, and the projection of the published wrench onto a moving joint.
final class SteelParentWrenchTests: XCTestCase {
    private let g: Float = 9.81
    private let dt: Float = 1 / 240
    private let length: Float = 0.5
    private let mass: Float = 1

    private func at(_ position: F3) -> Transform { Transform(position: position, rotation: Quat(real: 1, imag: .zero)) }

    private var options: SteelOptions {
        var options = SteelOptions.newtonSteel
        options.observables = [.bodyParentForce]
        options.iterations = 32
        return options
    }

    /// Rods along +x of their frames, hinged about +y; the first hangs from (0, 0, 2).
    private func chain(_ links: Int) -> SteelModel {
        var model = SteelModel(articulations: [rods(links)], worlds: 1, gravity: F3(0, 0, -g))
        model.groundEnabled = false
        return model
    }

    private func rods(_ links: Int) -> SteelArticulation {
        let rod = mass * length * length / 12
        let bodies = (0..<links).map { _ in
            SteelBody(mass: mass, inertia: F3(1e-4, rod, rod), com: F3(length / 2, 0, 0))
        }
        let joints = (0..<links).map { i -> SteelJoint in
            let anchor: F3 = i == 0 ? F3(0, 0, 2) : F3(length, 0, 0)
            return SteelJoint(
                type: .revolute, parent: Int32(i - 1), child: Int32(i), parentAnchor: at(anchor),
                axis: F3(0, 1, 0))
        }
        return SteelArticulation(bodies: bodies, joints: joints)
    }

    private func assertClose(
        _ actual: F3, _ expected: F3, _ tolerance: Float, _ what: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertLessThanOrEqual(
            simd_length(actual - expected), tolerance, "\(what): \(actual), expected \(expected)", file: file,
            line: line)
    }

    func testHangingChainCarriesTheWeightBelowEachJoint() throws {
        let links = 3
        let model = chain(links)
        let solver = try SteelMetalSolver(model: model, options: options)
        var state = SteelState(model: model)
        state.q[0] = .pi / 2  // every rod points straight down
        solver.upload(state)
        try solver.run(steps: 30, dt: dt)
        let wrenches = solver.bodyParentForces()
        XCTAssertEqual(wrenches.count, links)
        for (i, wrench) in wrenches.enumerated() {
            // The weight below acts along the vertical through every COM: no moment about the COM.
            assertClose(wrench.force, F3(0, 0, Float(links - i) * mass * g), 1e-4, "force on link \(i)")
            assertClose(wrench.torque, .zero, 1e-5, "torque on link \(i)")
        }
    }

    func testHeldChainTorquesMatchTheLeverArms() throws {
        let links = 3
        let model = chain(links)
        let solver = try SteelMetalSolver(model: model, options: options)
        var state = SteelState(model: model)
        // Horizontal at rest, joint torques cancel gravity (about +y, gravity -z: m g x).
        for i in 0..<links {
            var moment: Float = 0
            for k in i..<links {
                let arm: Float = (Float(k - i) + 0.5) * length
                moment += mass * g * arm
            }
            state.appliedTau[i] = -moment
        }
        solver.upload(state)
        try solver.run(steps: 30, dt: dt)
        var after = SteelState(model: model)
        solver.download(into: &after)
        XCTAssertLessThan(after.q.map(abs).max()!, 1e-5)
        for (i, wrench) in solver.bodyParentForces().enumerated() {
            assertClose(wrench.force, F3(0, 0, Float(links - i) * mass * g), 1e-4, "force on link \(i)")
            // The links beyond i hang their weight at lever arms (k - i) L from COM i.
            var moment = F3.zero
            for k in i + 1..<links {
                moment += simd_cross(F3(Float(k - i) * length, 0, 0), F3(0, 0, mass * g))
            }
            assertClose(wrench.torque, moment, 1e-4, "torque on link \(i)")
            // About its own hinge the wrench is the applied joint torque.
            let hinge = wrench.torque + simd_cross(F3(length / 2, 0, 0), wrench.force)
            XCTAssertEqual(hinge.y, state.appliedTau[i], accuracy: 1e-4)
        }
    }

    func testSwingingChainProjectsOntoTheAppliedJointTorques() throws {
        let links = 3
        let model = chain(links)
        let solver = try SteelMetalSolver(model: model, options: options)
        var state = SteelState(model: model)
        solver.upload(state)
        var worst: Float = 0
        for step in 0..<120 {
            solver.download(into: &state)
            // Rod i points along (cos phi, 0, -sin phi), phi the sum of the angles up to i.
            var phi: [Float] = []
            for i in 0..<links { phi.append((phi.last ?? 0) + state.q[i]) }
            for i in 0..<links { state.appliedTau[i] = 3 * sin(Float(step) * 0.05 + Float(i)) }
            solver.uploadControls(state)
            try solver.run(steps: 1, dt: dt)
            for (i, wrench) in solver.bodyParentForces().enumerated() {
                let arm = (length / 2) * F3(cos(phi[i]), 0, -sin(phi[i]))
                let hinge = wrench.torque + simd_cross(arm, wrench.force)
                worst = max(worst, abs(hinge.y - state.appliedTau[i]))
            }
        }
        solver.download(into: &state)
        // The chain swings through large angles and speeds, so the centripetal terms matter.
        XCTAssertGreaterThan(state.qd.map(abs).max()!, 2)
        XCTAssertLessThan(worst, 2e-3, "largest residual \(worst) N m")
    }

    func testGroundCarriesHalfOfALeverRestingOnItsTip() throws {
        // A rod hinged 0.2 m above a frictionless ground; its body frame sits at a massless tip sphere.
        let radius: Float = 0.05, height: Float = 0.2
        let rod = SteelBody(
            mass: mass, inertia: F3(1e-4, mass * length * length / 12, mass * length * length / 12),
            com: F3(-length / 2, 0, 0), shape: .sphere(radius: radius), friction: 0)
        let hinge = SteelJoint(
            type: .revolute, parent: -1, child: 0, parentAnchor: at(F3(0, 0, height)),
            childAnchor: at(F3(-length, 0, 0)), axis: F3(0, 1, 0))
        var model = SteelModel(
            articulations: [SteelArticulation(bodies: [rod], joints: [hinge])], worlds: 1,
            gravity: F3(0, 0, -g))
        model.groundFriction = 0
        var options = options
        options.observables = [.bodyParentForce, .contactForce]
        let solver = try SteelMetalSolver(model: model, options: options)
        solver.upload(SteelState(model: model))
        try solver.run(steps: 480, dt: dt)
        var state = SteelState(model: model)
        solver.download(into: &state)
        let drop = (height - radius) / length  // sine of the resting angle below horizontal
        XCTAssertEqual(sin(state.q[0]), drop, accuracy: 1e-3)
        // Frictionless: the ground pushes straight up at the tip, the moments about the hinge
        // halve the weight between hinge and ground.
        var ground = F3.zero
        for contact in solver.contactForces() {
            ground += contact.bodyA == 0 ? contact.wrench.force : -contact.wrench.force
        }
        assertClose(ground, F3(0, 0, mass * g / 2), 2e-3, "ground force")
        let wrench = try XCTUnwrap(solver.bodyParentForces().first)
        assertClose(wrench.force, F3(0, 0, mass * g / 2), 2e-3, "hinge force")
        // The hinge force acts (L/2) cos(theta) behind the COM.
        let lever = (length / 2) * (1 - drop * drop).squareRoot()
        assertClose(wrench.torque, F3(0, lever * mass * g / 2, 0), 1e-3, "torque about the COM")
    }

    func testRequestingTheWrenchLeavesTheMotionUnchanged() throws {
        let model = chain(3)
        var plain = options
        plain.observables = []
        var finals: [[Float]] = []
        for options in [plain, options] {
            let solver = try SteelMetalSolver(model: model, options: options)
            solver.upload(SteelState(model: model))
            try solver.run(steps: 60, dt: dt)
            var state = SteelState(model: model)
            solver.download(into: &state)
            finals.append(state.q + state.qd)
            XCTAssertEqual(solver.bodyParentForces().isEmpty, options.observables.isEmpty)
        }
        XCTAssertEqual(finals[0], finals[1])
    }

    func testUnsupportedConfigurationsAreRejected() throws {
        func rejects(_ build: @autoclosure () throws -> Any, _ what: String) {
            XCTAssertThrowsError(try build(), what) { error in
                XCTAssertTrue("\(error)".contains("body_parent_f"), "\(what): \(error)")
            }
        }
        let model = chain(2)
        var kinetic = SteelOptions()
        kinetic.observables = [.bodyParentForce]
        rejects(try SteelMetalSolver(model: model, options: kinetic), "kinetic flows")
        // The chain's tip pinned back to the world.
        let pin = SteelLoopClosure(
            bodyA: -1, bodyB: 1, rA: F3(2 * length, 0, 2), rB: F3(length, 0, 0), lockRotation: false)
        let closed = SteelModel(articulations: [rods(2)], worlds: 1, gravity: F3(0, 0, -g), closures: [pin])
        rejects(try SteelMetalSolver(model: closed, options: options), "loop closure")
        let input = try ColoredSceneInput(
            name: "Parent wrench", model: model, state: SteelState(model: model),
            options: options, frameDuration: Double(dt), substeps: 1)
        rejects(try ColoredScenePacker.pack(input), "colored")
    }
}
