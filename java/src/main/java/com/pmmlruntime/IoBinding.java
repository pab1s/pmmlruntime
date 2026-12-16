package com.pmmlruntime;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * IoBinding — like ORT {@code IoBinding}, over a Java-side state holder.
 *
 * <p>Bind inputs ({@link #bindInput}) and the outputs you want
 * ({@link #bindOutput}), then call
 * {@link PmmlSession#runWithIoBinding(IoBinding)}; {@link #getOutputs()} then
 * returns the (filtered) outputs of that run.
 *
 * <p>Honest v1 implementation: there is no native binding object. The session
 * runs the generic JNI {@code nRun} over the bound inputs (single row) and
 * filters to the bound outputs afterwards. MULTI-row binding and a native
 * binding handle land with the Phase-1 core {@code IoBinding}.
 *
 * <p>INTEGRATION-TODO: repoint at the core {@code IoBinding}
 * ({@code bind_input}/{@code bind_output}/{@code run}/{@code get_outputs})
 * when it lands in Phase 1 (§3.4).
 */
public final class IoBinding {

    private final Map<String, Object> inputs = new LinkedHashMap<>();
    private final List<String> outputNames = new ArrayList<>();
    private Map<String, Object> outputs = new LinkedHashMap<>();

    public IoBinding() {}

    /** Bind one input value ({@code Number}/{@code String}/{@code Boolean}/{@code null}). */
    public IoBinding bindInput(String name, Object value) {
        Objects.requireNonNull(name, "name");
        inputs.put(name, value);
        return this;
    }

    /** Request one output by name; repeatable, order is preserved in {@link #getOutputs()}. */
    public IoBinding bindOutput(String name) {
        Objects.requireNonNull(name, "name");
        if (!outputNames.contains(name)) outputNames.add(name);
        return this;
    }

    /** Bound inputs (copy). */
    public Map<String, Object> getInputs() {
        return new LinkedHashMap<>(inputs);
    }

    /** Bound output names, in bind order (copy); empty means "all outputs". */
    public List<String> getOutputNames() {
        return new ArrayList<>(outputNames);
    }

    /**
     * Outputs of the last {@link PmmlSession#runWithIoBinding(IoBinding)} run
     * (copy), or an empty map if this binding has not been run yet.
     */
    public Map<String, Object> getOutputs() {
        return new LinkedHashMap<>(outputs);
    }

    /** Drop all bound inputs (bound outputs and last outputs are kept). */
    public void clearInputs() { inputs.clear(); }

    /** Drop all bound outputs and last outputs (bound inputs are kept). */
    public void clearOutputs() {
        outputNames.clear();
        outputs = new LinkedHashMap<>();
    }

    boolean hasBoundOutputs() { return !outputNames.isEmpty(); }

    void setOutputs(Map<String, Object> outputs) {
        this.outputs = (outputs == null
            ? new LinkedHashMap<>()
            : new LinkedHashMap<>(outputs));
    }
}
