package com.pmmlruntime;

/**
 * Alias spelling for {@link PmmlRunOptions} (the Phase-4 brief names the class
 * {@code RunOptions}; the master plan names it {@code PmmlRunOptions}).
 * Instances are accepted anywhere a {@link PmmlRunOptions} is expected.
 */
public class RunOptions extends PmmlRunOptions {

    public RunOptions() { super(); }

    public RunOptions(String tag, String logLevel) { super(tag, logLevel); }

    @Override public RunOptions setTag(String tag) { super.setTag(tag); return this; }

    @Override public RunOptions setLogLevel(String logLevel) { super.setLogLevel(logLevel); return this; }

    @Override public RunOptions setLogLevel(LogLevel logLevel) { super.setLogLevel(logLevel); return this; }
}
