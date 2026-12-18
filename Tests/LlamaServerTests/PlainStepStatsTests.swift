import XCTest

final class PlainStepStatsTests: XCTestCase {

    func testZeroStepsSummary() {
        XCTAssertEqual(PlainStepStats().summary(), "no plain steps recorded")
    }

    func testHostIsWallMinusWaitAndSample() {
        var s = PlainStepStats()
        s.record(gpuWait: 0.043, sample: 0.0003, decode: 0, emit: 0, wall: 0.0437)
        XCTAssertEqual(s.stepCount, 1)
        XCTAssertEqual(s.summary(),
                       "gpu-wait 43.00ms/step + sample 0.30ms/step + host 0.40ms/step = wall 43.70ms/step (1 steps); decode 0.00ms/step + emit 0.00ms/step + other 0.40ms/step")
    }

    func testStepsAverageAndSplitHost() {
        var s = PlainStepStats()
        s.record(gpuWait: 0.040, sample: 0.001, decode: 0.005, emit: 0.001, wall: 0.047)
        s.record(gpuWait: 0.050, sample: 0.001, decode: 0.015, emit: 0.003, wall: 0.069)
        XCTAssertEqual(s.stepCount, 2)
        XCTAssertEqual(s.summary(),
                       "gpu-wait 45.00ms/step + sample 1.00ms/step + host 12.00ms/step = wall 58.00ms/step (2 steps); decode 10.00ms/step + emit 2.00ms/step + other 0.00ms/step")
    }

    func testDecodeAndEmitWithOtherResidual() {
        var s = PlainStepStats()
        s.record(gpuWait: 0.009, sample: 0.001, decode: 0.100, emit: 0.040, wall: 0.155)
        XCTAssertEqual(s.summary(),
                       "gpu-wait 9.00ms/step + sample 1.00ms/step + host 145.00ms/step = wall 155.00ms/step (1 steps); decode 100.00ms/step + emit 40.00ms/step + other 5.00ms/step")
    }

    func testNegativeDurationsClampAndHostNeverNegative() {
        var s = PlainStepStats()
        s.record(gpuWait: -1, sample: 0.002, decode: -0.005, emit: -0.003, wall: 0.001)
        XCTAssertEqual(s.summary(),
                       "gpu-wait 0.00ms/step + sample 2.00ms/step + host 0.00ms/step = wall 1.00ms/step (1 steps); decode 0.00ms/step + emit 0.00ms/step + other 0.00ms/step")
    }

    func testOtherNeverNegativeWhenSplitExceedsHost() {
        var s = PlainStepStats()
        s.record(gpuWait: 0.001, sample: 0.001, decode: 0.030, emit: 0.020, wall: 0.010)
        XCTAssertEqual(s.summary(),
                       "gpu-wait 1.00ms/step + sample 1.00ms/step + host 8.00ms/step = wall 10.00ms/step (1 steps); decode 30.00ms/step + emit 20.00ms/step + other 0.00ms/step")
    }
}
