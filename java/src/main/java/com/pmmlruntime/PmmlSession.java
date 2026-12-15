package com.pmmlruntime;

import java.io.Closeable;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * PmmlSession — like OrtSession, wraps a native session handle (long).
 * AutoCloseable; holds a jlong handle to the boxed Rust session, not a direct
 * Rust {@code Session} reference.
 *
 * <p>Scoring is generic: {@link #run(Map)} sends every entry of the input map
 * through the JNI {@code nRun(handle, String[] names, Object[] values,
 * String[] outputNames)} overload. Values are converted natively:
 * {@code Number} -&gt; {@code Continuous}, {@code String} -&gt;
 * {@code Session::string_to_value(field, s)} (categorical-aware),
 * {@code Boolean} -&gt; {@code Continuous} 1/0, {@code null} -&gt; {@code Missing}.
 * Outputs come back typed ({@code Double} / {@code String} / {@code null}) for
 * every output of the run, optionally filtered to {@code outputNames}
 * (filtered post-run in Rust until the Phase-1 core filter lands).
 */
public final class PmmlSession implements Closeable {
    private long handle;

    private PmmlSession(long handle) { this.handle = handle; }

    public static PmmlSession fromFile(PmmlEnv env, String path) {
        return fromFile(env, path, null);
    }

    public static PmmlSession fromFile(PmmlEnv env, String path, PmmlSessionOptions options) {
        long envHandle = requireEnvHandle(env);
        if (path == null || path.isBlank()) {
            throw new PmmlException(PmmlException.ErrorCode.INVALID_ARGUMENT,
                "path must not be null or blank");
        }
        PmmlSessionOptions opts = (options == null ? new PmmlSessionOptions() : options);
        opts.validate();
        long h = nCreateSession(envHandle, path, opts.graphLevelCode(),
            opts.intraOpNumThreads, opts.interOpNumThreads,
            opts.providersArray(), opts.flattenedConfigEntries());
        if (h == 0) {
            throw new PmmlException(PmmlException.ErrorCode.UNKNOWN,
                "failed to create session for " + path);
        }
        return new PmmlSession(h);
    }

    public static PmmlSession fromBytes(PmmlEnv env, byte[] pmml) {
        return fromBytes(env, pmml, null);
    }

    public static PmmlSession fromBytes(PmmlEnv env, byte[] pmml, PmmlSessionOptions options) {
        long envHandle = requireEnvHandle(env);
        if (pmml == null || pmml.length == 0) {
            throw new PmmlException(PmmlException.ErrorCode.INVALID_ARGUMENT,
                "pmml bytes must not be null or empty");
        }
        PmmlSessionOptions opts = (options == null ? new PmmlSessionOptions() : options);
        opts.validate();
        long h = nCreateSessionFromBytes(envHandle, pmml, opts.graphLevelCode(),
            opts.intraOpNumThreads, opts.interOpNumThreads,
            opts.providersArray(), opts.flattenedConfigEntries());
        if (h == 0) {
            throw new PmmlException(PmmlException.ErrorCode.UNKNOWN,
                "failed to create session from bytes (" + pmml.length + " bytes)");
        }
        return new PmmlSession(h);
    }

    private static long requireEnvHandle(PmmlEnv env) {
        if (env == null || env.getHandle() == 0) {
            throw new PmmlException(PmmlException.ErrorCode.INVALID_ARGUMENT,
                "env must not be null or closed");
        }
        return env.getHandle();
    }

    private void requireOpen() {
        if (handle == 0) {
            throw new PmmlException(PmmlException.ErrorCode.INVALID_ARGUMENT, "session is closed");
        }
    }

    // ------------------------------------------------------------------
    // Metadata
    //
    // INTEGRATION-TODO: repoint nGetInputNames/nGetOutputNames/nGetNodeInfos
    // at Session::inputs()/outputs() (NodeInfo) and Session::symbol_name()
    // when the Phase-1 core contract lands; today they are derived from
    // session.ir (active mining fields, else field_names sorted by id).
    // ------------------------------------------------------------------

    /** Active input field names, in mining-schema order. */
    public List<String> getInputNames() {
        requireOpen();
        String[] names = nGetInputNames(handle);
        return (names == null ? new ArrayList<>() : new ArrayList<>(Arrays.asList(names)));
    }

    /** Declared output names, or {@code ["predictedValue"]} when none are declared. */
    public List<String> getOutputNames() {
        requireOpen();
        String[] names = nGetOutputNames(handle);
        return (names == null ? new ArrayList<>() : new ArrayList<>(Arrays.asList(names)));
    }

    /**
     * Node metadata for the inputs, populated with name/dataType/opType from
     * the PMML {@code DataDictionary}. Alias: {@link #getInputNodeInfos()}.
     */
    public List<NodeInfo> getNodeInfos() {
        return getInputNodeInfos();
    }

    /** Alias spelling used in the master plan ({@code getNodeInfo()}). */
    public List<NodeInfo> getNodeInfo() {
        return getInputNodeInfos();
    }

    /** Node metadata for the active inputs (name/dataType/opType). */
    public List<NodeInfo> getInputNodeInfos() {
        requireOpen();
        return nodeInfos(true);
    }

    /** Node metadata for the declared outputs (name/dataType/opType). */
    public List<NodeInfo> getOutputNodeInfos() {
        requireOpen();
        return nodeInfos(false);
    }

    /** ORT/Python-style alias for {@link #getInputNodeInfos()}. */
    public List<NodeInfo> getInputs() { return getInputNodeInfos(); }

    /** ORT/Python-style alias for {@link #getOutputNodeInfos()}. */
    public List<NodeInfo> getOutputs() { return getOutputNodeInfos(); }

    private List<NodeInfo> nodeInfos(boolean inputs) {
        String[] flat = nGetNodeInfos(handle, inputs);
        List<NodeInfo> out = new ArrayList<>();
        if (flat == null) return out;
        for (int i = 0; i + 2 < flat.length; i += 3) {
            out.add(new NodeInfo(flat[i], flat[i + 1], flat[i + 2]));
        }
        return out;
    }

    // ------------------------------------------------------------------
    // Scoring
    // ------------------------------------------------------------------

    /** Score one row; returns every output of the run as a typed map. */
    public Map<String, Object> run(Map<String, Object> inputs) {
        return run(inputs, (List<String>) null, null);
    }

    /** Score one row, keeping only {@code outputNames} (null = all outputs). */
    public Map<String, Object> run(Map<String, Object> inputs, List<String> outputNames) {
        return run(inputs, outputNames, null);
    }

    /**
     * Score one row with run options. The options are accepted and stored on
     * {@code options} only (see {@link PmmlRunOptions} INTEGRATION-TODO).
     */
    public Map<String, Object> run(Map<String, Object> inputs, PmmlRunOptions options) {
        return run(inputs, (List<String>) null, options);
    }

    /**
     * Score one row, keeping only {@code outputNames}, with run options
     * (stored only, see {@link PmmlRunOptions}).
     */
    public Map<String, Object> run(Map<String, Object> inputs, List<String> outputNames,
                                   PmmlRunOptions options) {
        requireOpen();
        if (inputs == null) {
            throw new PmmlException(PmmlException.ErrorCode.INVALID_ARGUMENT,
                "inputs must not be null");
        }
        // options are stored only in v1 (no native per-run knob yet); the
        // parameter exists so callers do not change when run_with lands.
        String[] names = new String[inputs.size()];
        Object[] values = new Object[inputs.size()];
        int i = 0;
        for (Map.Entry<String, Object> entry : inputs.entrySet()) {
            names[i] = entry.getKey();
            values[i] = entry.getValue();
            i++;
        }
        String[] outNames = (outputNames == null ? null : outputNames.toArray(new String[0]));
        Object[] flat = nRun(handle, names, values, outNames);
        Map<String, Object> out = new LinkedHashMap<>();
        if (flat == null) {
            // Native code throws PmmlException on failure; a null return with
            // no pending exception means an empty/degenerate result.
            throw new PmmlException(PmmlException.ErrorCode.UNKNOWN, "nRun returned no outputs");
        }
        for (int j = 0; j + 1 < flat.length; j += 2) {
            out.put((String) flat[j], flat[j + 1]);
        }
        return out;
    }

    /**
     * Run a binding: score its bound inputs (single row) and keep only its
     * bound outputs (all outputs when none are bound). The result is also
     * stored on the binding, readable via {@link IoBinding#getOutputs()}.
     */
    public Map<String, Object> runWithIoBinding(IoBinding binding) {
        return runWithIoBinding(binding, null);
    }

    /** {@link #runWithIoBinding(IoBinding)} with run options (stored only). */
    public Map<String, Object> runWithIoBinding(IoBinding binding, PmmlRunOptions options) {
        requireOpen();
        if (binding == null) {
            throw new PmmlException(PmmlException.ErrorCode.INVALID_ARGUMENT,
                "binding must not be null");
        }
        List<String> outNames = binding.hasBoundOutputs() ? binding.getOutputNames() : null;
        Map<String, Object> out = run(new LinkedHashMap<>(binding.getInputs()), outNames, options);
        binding.setOutputs(out);
        return new LinkedHashMap<>(out);
    }

    // JNI natives (implemented in java/native/src/lib.rs, class PmmlSession)
    private static native long nCreateSession(long envHandle, String path, int graphLevel,
                                              int intraOpNumThreads, int interOpNumThreads,
                                              String[] providers, String[] configEntries);
    private static native long nCreateSessionFromBytes(long envHandle, byte[] bytes, int graphLevel,
                                                       int intraOpNumThreads, int interOpNumThreads,
                                                       String[] providers, String[] configEntries);
    private static native Object[] nRun(long handle, String[] names, Object[] values,
                                        String[] outputNames);
    private static native String[] nGetInputNames(long handle);
    private static native String[] nGetOutputNames(long handle);
    private static native String[] nGetNodeInfos(long handle, boolean inputs);
    private static native void nRelease(long handle);

    @Override public void close() {
        if (handle != 0) { long h = handle; handle = 0; nRelease(h); }
    }

    static { NativeLoader.load(); }
}
