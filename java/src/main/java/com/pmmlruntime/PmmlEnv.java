package com.pmmlruntime;

import java.io.Closeable;

/**
 * PmmlEnv — like OrtEnvironment (holds global threadpool + logger, shared across Sessions).
 * Wraps a real native env handle ({@code Box<REnv>} in Rust) via JNI.
 * {@link Closeable} (hence {@link AutoCloseable}); {@link #close()} releases the
 * native env. Sessions created from this env hold their own clone of the Rust
 * env ({@code Arc} inner), so closing the env does not invalidate live sessions.
 */
public final class PmmlEnv implements Closeable {
    private long handle; // boxed Rust PmmlEnv as jlong

    private PmmlEnv(long handle) { this.handle = handle; }

    public static PmmlEnv create() {
        NativeLoader.load();
        long h = nCreateEnv();
        if (h == 0) {
            throw new PmmlException(PmmlException.ErrorCode.UNKNOWN, "failed to create PmmlEnv");
        }
        return new PmmlEnv(h);
    }

    public PmmlSession createSession(String path) {
        return PmmlSession.fromFile(this, path);
    }

    public PmmlSession createSession(String path, PmmlSessionOptions options) {
        return PmmlSession.fromFile(this, path, options);
    }

    public PmmlSession createSessionFromBytes(byte[] pmml) {
        return PmmlSession.fromBytes(this, pmml);
    }

    public PmmlSession createSessionFromBytes(byte[] pmml, PmmlSessionOptions options) {
        return PmmlSession.fromBytes(this, pmml, options);
    }

    long getHandle() { return handle; }

    boolean isClosed() { return handle == 0; }

    // JNI natives (implemented in java/native/src/lib.rs, class PmmlEnv)
    private static native long nCreateEnv();
    private static native void nReleaseEnv(long handle);

    @Override public void close() {
        if (handle != 0) {
            long h = handle;
            handle = 0;
            nReleaseEnv(h);
        }
    }
}
