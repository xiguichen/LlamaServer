import Foundation

/// Pure naming rule for MoE routing traces (`LLAMA_MOE_CACHE_TRACE` in the
/// fork). The fork opens the trace with "wb" each time an expert cache is
/// created, and the engine recreates its context every few generations, so
/// every target-context creation gets its own file. Names sort in creation
/// order, which is the order the fork's `scripts/moe-cache-layout.py`
/// concatenates them in.
enum MoeTraceSpec {
    static let environmentKey = "LLAMA_MOE_CACHE_TRACE"
    static let fileExtension = "mct"

    /// `moe-trace-<session>-<index>.mct`, index zero-padded so a plain sort
    /// keeps creation order past 9 files.
    static func fileName(session: String, index: Int) -> String {
        "moe-trace-\(session)-\(String(format: "%04d", max(0, index))).\(fileExtension)"
    }

    /// Session stamp in UTC (`yyyyMMdd-HHmmss`), fixed per engine.
    static func session(for date: Date) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = TimeZone(identifier: "UTC")
        f.dateFormat = "yyyyMMdd-HHmmss"
        return f.string(from: date)
    }
}
