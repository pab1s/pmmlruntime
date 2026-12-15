package com.pmmlruntime;

/**
 * Maps PmmlErrorCode + message from PmmlStatus (like OrtException).
 *
 * <p>The numeric {@link #code} values mirror the C {@code PmmlErrorCode}
 * enum in {@code include/pmml_runtime.h} ({@code PMML_OK} .. {@code PMML_ERR_UNKNOWN}),
 * so {@code new PmmlException(-1, ...)} style legacy constructions map to
 * {@link ErrorCode#UNKNOWN} rather than losing the code entirely.
 */
public class PmmlException extends RuntimeException {

    /** Mirror of the C {@code PmmlErrorCode} values (0..8). */
    public enum ErrorCode {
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

        ErrorCode(int code) { this.code = code; }

        /** Numeric C code ({@code OK == 0}). */
        public int code() { return code; }

        /** Numeric C code ({@code OK == 0}). */
        public int getCode() { return code; }

        /** Map a numeric C code to an enum value; unknown codes become {@link #UNKNOWN}. */
        public static ErrorCode fromCode(int code) {
            for (ErrorCode value : values()) {
                if (value.code == code) return value;
            }
            return UNKNOWN;
        }
    }

    /** Numeric C error code (mirrors {@code PmmlErrorCode}); kept for backward compatibility. */
    public final int code;

    /** Error code as {@link ErrorCode}; derived from {@link #code} in the {@code (int, String)} ctor. */
    public final ErrorCode errorCode;

    public PmmlException(int code, String message) {
        super(message);
        this.code = code;
        this.errorCode = ErrorCode.fromCode(code);
    }

    public PmmlException(ErrorCode errorCode, String message) {
        super(message);
        this.code = (errorCode == null ? ErrorCode.UNKNOWN : errorCode).code();
        this.errorCode = (errorCode == null ? ErrorCode.UNKNOWN : errorCode);
    }

    /** Message-only ctor (used by JNI {@code ThrowNew} paths); maps to {@link ErrorCode#UNKNOWN}. */
    public PmmlException(String message) {
        super(message);
        this.code = ErrorCode.UNKNOWN.code();
        this.errorCode = ErrorCode.UNKNOWN;
    }

    public ErrorCode getErrorCode() { return errorCode; }

    /** Top-level mirror enum ({@link PmmlErrorCode}), kept in sync with {@link #errorCode}. */
    public PmmlErrorCode getPmmlErrorCode() { return PmmlErrorCode.fromCode(code); }
}
