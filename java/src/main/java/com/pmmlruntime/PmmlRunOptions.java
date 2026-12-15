package com.pmmlruntime;

/**
 * Per-run options — like ORT {@code RunOptions}.
 *
 * <p>Accepted by the {@code PmmlSession.run(Map, ...)} overloads and stored on
 * this object only: there is no per-run native knob yet.
 *
 * <p>INTEGRATION-TODO: when the Phase-1 core lands
 * {@code Session::run_with(&self, batch, output_names, &RunOptions)}, pass
 * {@code tag}/{@code logLevel} through the generic JNI {@code nRun} (or a
 * run-with-options overload) instead of storing them Java-side only.
 */
public class PmmlRunOptions {

    /** Log levels mirroring the C {@code PmmlLogLevel} enum (0..4). */
    public enum LogLevel {
        VERBOSE(0),
        INFO(1),
        WARNING(2),
        ERROR(3),
        FATAL(4);

        private final int code;

        LogLevel(int code) { this.code = code; }

        public int code() { return code; }

        public int getCode() { return code; }

        public static LogLevel fromCode(int code) {
            for (LogLevel value : values()) {
                if (value.code == code) return value;
            }
            return WARNING;
        }
    }

    /** Run tag for diagnostics; may be {@code null}. */
    public String tag;

    /**
     * Log level name (e.g. {@code "WARNING"}); {@code null} means the runtime
     * default. Stored only for now (see class doc).
     */
    public String logLevel;

    public PmmlRunOptions() {}

    public PmmlRunOptions(String tag, String logLevel) {
        this.tag = tag;
        this.logLevel = logLevel;
    }

    public PmmlRunOptions setTag(String tag) {
        this.tag = tag;
        return this;
    }

    public PmmlRunOptions withTag(String tag) { return setTag(tag); }

    public String getTag() { return tag; }

    public PmmlRunOptions setLogLevel(String logLevel) {
        this.logLevel = logLevel;
        return this;
    }

    public PmmlRunOptions setLogLevel(LogLevel logLevel) {
        this.logLevel = (logLevel == null ? null : logLevel.name());
        return this;
    }

    public PmmlRunOptions withLogLevel(String logLevel) { return setLogLevel(logLevel); }

    public PmmlRunOptions withLogLevel(LogLevel logLevel) { return setLogLevel(logLevel); }

    public String getLogLevel() { return logLevel; }
}
