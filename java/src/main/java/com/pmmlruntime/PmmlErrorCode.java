package com.pmmlruntime;

/**
 * Mirror of the C {@code PmmlErrorCode} values (0..8), as a top-level enum.
 *
 * <p>This is the same code space as {@link PmmlException.ErrorCode}; the nested
 * enum is the primary type carried by {@link PmmlException#errorCode}. This
 * top-level form exists for callers that prefer the plan's {@code PmmlErrorCode}
 * naming (matching the C type in {@code include/pmml_runtime.h}).
 * INTEGRATION-TODO: harmonise to a single enum when the Phase-1 core contract
 * lands and the integrator picks one spelling.
 */
public enum PmmlErrorCode {
    OK(0),
    INVALID_ARGUMENT(1),
    IO(2),
    PARSE(3),
    UNSUPPORTED_MARKUP(4),
    INVALID_VALUE(5),
    VALIDATION(6),
    OOM(7),
    UNKNOWN(8);

    private final int code;

    PmmlErrorCode(int code) { this.code = code; }

    /** Numeric C code ({@code OK == 0}). */
    public int code() { return code; }

    /** Numeric C code ({@code OK == 0}). */
    public int getCode() { return code; }

    /** Map a numeric C code to an enum value; unknown codes become {@link #UNKNOWN}. */
    public static PmmlErrorCode fromCode(int code) {
        for (PmmlErrorCode value : values()) {
            if (value.code == code) return value;
        }
        return UNKNOWN;
    }

    /** Convert to the nested {@link PmmlException.ErrorCode} spelling. */
    public PmmlException.ErrorCode toErrorCode() {
        return PmmlException.ErrorCode.fromCode(code);
    }
}
