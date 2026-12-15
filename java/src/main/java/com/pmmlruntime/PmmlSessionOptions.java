package com.pmmlruntime;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Session creation options — like ORT {@code SessionOptions}.
 *
 * <p>Graph level is applied natively via the Rust {@code SessionOptions} today.
 * Threads / providers / config entries are stored (and providers validated
 * Java-side) and carried into the native session box.
 *
 * <p>INTEGRATION-TODO: when the Phase-1 core lands the new
 * {@code SessionOptions} fields ({@code intra_op_num_threads},
 * {@code inter_op_num_threads}, {@code providers},
 * {@code config_entries}), repoint the native create overload so those stored
 * values are applied to the core options instead of only being retained.
 */
public class PmmlSessionOptions {

    /** Graph optimization level; numeric values mirror the C/Rust enums (0..3). */
    public enum GraphLevel {
        DISABLE_ALL(0),
        ENABLE_BASIC(1),
        ENABLE_EXTENDED(2),
        ENABLE_ALL(3);

        private final int code;

        GraphLevel(int code) { this.code = code; }

        public int code() { return code; }

        public int getCode() { return code; }

        public static GraphLevel fromCode(int code) {
            for (GraphLevel value : values()) {
                if (value.code == code) return value;
            }
            return ENABLE_BASIC;
        }
    }

    /** Graph optimization level (default {@link GraphLevel#ENABLE_BASIC}). */
    public GraphLevel graphLevel = GraphLevel.ENABLE_BASIC;

    /** Intra-op threads; {@code 0} = runtime default. Stored, see class doc. */
    public int intraOpNumThreads = 0;

    /** Inter-op threads; {@code 0} = runtime default. Stored, see class doc. */
    public int interOpNumThreads = 0;

    /** Execution provider names; only {@code "CPU"} is known. */
    public List<String> providers = new ArrayList<>(List.of("CPU"));

    /** Free-form config entries (key/value). Stored, see class doc. */
    public Map<String, String> configEntries = new LinkedHashMap<>();

    public PmmlSessionOptions() {}

    public PmmlSessionOptions setGraphLevel(GraphLevel graphLevel) {
        this.graphLevel = (graphLevel == null ? GraphLevel.ENABLE_BASIC : graphLevel);
        return this;
    }

    public PmmlSessionOptions setGraphLevel(int graphLevel) {
        this.graphLevel = GraphLevel.fromCode(graphLevel);
        return this;
    }

    public GraphLevel getGraphLevel() { return graphLevel; }

    /** Alias matching the Rust/C field name. */
    public GraphLevel getGraphOptimizationLevel() { return graphLevel; }

    public PmmlSessionOptions setIntraOpNumThreads(int intraOpNumThreads) {
        this.intraOpNumThreads = intraOpNumThreads;
        return this;
    }

    public int getIntraOpNumThreads() { return intraOpNumThreads; }

    public PmmlSessionOptions setInterOpNumThreads(int interOpNumThreads) {
        this.interOpNumThreads = interOpNumThreads;
        return this;
    }

    public int getInterOpNumThreads() { return interOpNumThreads; }

    public PmmlSessionOptions setProviders(List<String> providers) {
        this.providers = (providers == null ? new ArrayList<>() : new ArrayList<>(providers));
        return this;
    }

    public PmmlSessionOptions addProvider(String provider) {
        if (providers == null) providers = new ArrayList<>();
        providers.add(provider);
        return this;
    }

    public List<String> getProviders() { return providers; }

    public PmmlSessionOptions setConfigEntries(Map<String, String> configEntries) {
        this.configEntries = (configEntries == null
            ? new LinkedHashMap<>()
            : new LinkedHashMap<>(configEntries));
        return this;
    }

    public PmmlSessionOptions addConfigEntry(String key, String value) {
        if (configEntries == null) configEntries = new LinkedHashMap<>();
        configEntries.put(key, value);
        return this;
    }

    public Map<String, String> getConfigEntries() { return configEntries; }

    /**
     * Validate providers Java-side: only {@code "CPU"} (case-insensitive) is a
     * known provider; anything else (or a null/blank entry) is an
     * {@link PmmlException.ErrorCode#INVALID_ARGUMENT} error, mirroring the
     * Phase-1 rule that unknown providers must fail loudly instead of silently
     * falling back to CPU. Called by session creation, not by the setters, so
     * options can be assembled freely and are rejected at create time.
     */
    public void validate() {
        if (providers == null) return;
        for (String provider : providers) {
            if (provider == null || provider.isBlank()) {
                throw new PmmlException(PmmlException.ErrorCode.INVALID_ARGUMENT,
                    "unknown execution provider: " + provider + " (available: [CPU])");
            }
            if (!"CPU".equalsIgnoreCase(provider.trim())) {
                throw new PmmlException(PmmlException.ErrorCode.INVALID_ARGUMENT,
                    "unknown execution provider: " + provider + " (available: [CPU])");
            }
        }
        if (intraOpNumThreads < 0 || interOpNumThreads < 0) {
            throw new PmmlException(PmmlException.ErrorCode.INVALID_ARGUMENT,
                "thread counts must be >= 0 (intraOpNumThreads=" + intraOpNumThreads
                    + ", interOpNumThreads=" + interOpNumThreads + ")");
        }
    }

    /** Flattened config entries as alternating key/value, for the native overload. */
    String[] flattenedConfigEntries() {
        if (configEntries == null || configEntries.isEmpty()) return new String[0];
        String[] flat = new String[configEntries.size() * 2];
        int i = 0;
        for (Map.Entry<String, String> entry : configEntries.entrySet()) {
            flat[i++] = entry.getKey();
            flat[i++] = entry.getValue();
        }
        return flat;
    }

    String[] providersArray() {
        if (providers == null || providers.isEmpty()) return new String[0];
        return providers.toArray(new String[0]);
    }

    int graphLevelCode() {
        return (graphLevel == null ? GraphLevel.ENABLE_BASIC : graphLevel).code();
    }
}
