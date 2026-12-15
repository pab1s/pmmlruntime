package com.pmmlruntime;

import org.junit.Test;
import static org.junit.Assert.*;
import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public class InferenceTest {

    private static String findModel(String fileName) {
        String userDir = System.getProperty("user.dir", ".");
        String[] roots = {
            ".", "..", "../..", "../../..",
            userDir, userDir + "/..", userDir + "/../..", userDir + "/../../.."
        };
        for (String root : roots) {
            File candidate = new File(root, "bench/pmml/" + fileName);
            if (candidate.exists()) return candidate.getAbsolutePath();
        }
        // Default: let the native layer report the missing file.
        return "bench/pmml/" + fileName;
    }

    private static Map<String, Object> irisInput() {
        Map<String, Object> in = new LinkedHashMap<>();
        in.put("Petal.Length", 1.4);
        in.put("Petal.Width", 0.2);
        return in;
    }

    @Test public void scoresIris() throws Exception {
        try (PmmlEnv env = PmmlEnv.create();
             PmmlSession s = PmmlSession.fromFile(env, findModel("DecisionTreeIris.pmml"))) {
            Map<String, Object> out = s.run(irisInput());
            assertTrue("expected predictedValue in " + out, out.containsKey("predictedValue"));
            assertEquals("setosa", out.get("predictedValue"));
            assertTrue(out.get("predictedValue") instanceof String);
            // Declared probability outputs are typed Doubles.
            assertTrue(out.get("probability(setosa)") instanceof Double);
        }
    }

    @Test public void irisMetadata() throws Exception {
        try (PmmlEnv env = PmmlEnv.create();
             PmmlSession s = PmmlSession.fromFile(env, findModel("DecisionTreeIris.pmml"))) {
            List<String> inputs = s.getInputNames();
            assertTrue(inputs.contains("Petal.Length"));
            assertTrue(inputs.contains("Petal.Width"));
            assertFalse("target field must not be an active input: " + inputs,
                inputs.contains("Species"));

            List<NodeInfo> infos = s.getNodeInfos();
            assertTrue(infos.stream().anyMatch(info ->
                info.name().equals("Petal.Length")
                    && info.dataType().equals("double")
                    && info.opType().equals("continuous")));

            assertTrue(s.getOutputNames().contains("probability(setosa)"));
            assertTrue(s.getOutputNodeInfos().stream().anyMatch(info ->
                info.name().equals("probability(setosa)")
                    && info.dataType().equals("double")
                    && info.opType().equals("continuous")));
        }
    }

    @Test public void gradientBoosterRunWithX() throws Exception {
        // INTEGRATION-TODO: on the base core the final MiningModel row for
        // this fixture carries only the String predictedValue/target (the
        // inner decisionFunction/probability segment outputs are not
        // propagated to the final row), so there is no Double output to
        // assert here yet. Numeric Double outputs are asserted on fixtures
        // whose final row is continuous (see regressionReturnsNumericDouble
        // and the Iris probabilities above); strengthen this test when the
        // core surfaces segment outputs.
        try (PmmlEnv env = PmmlEnv.create();
             PmmlSession s = PmmlSession.fromFile(env, findModel("GradientBoosterTest.pmml"))) {
            assertEquals(List.of("x"), s.getInputNames());
            Map<String, Object> out = s.run(Map.of("x", 0.5));
            assertEquals("event", out.get("predictedValue"));
        }
    }

    @Test public void regressionReturnsNumericDoubleOutput() throws Exception {
        try (PmmlEnv env = PmmlEnv.create();
             PmmlSession s = PmmlSession.fromFile(env, findModel("RegressionOutputTest.pmml"))) {
            Map<String, Object> out = s.run(Map.of("input", 3.0));
            Object predicted = out.get("predictedValue");
            assertTrue("expected Double predictedValue, got " + predicted,
                predicted instanceof Double);
            assertEquals(6.0, (Double) predicted, 1e-9);
        }
    }

    @Test public void categoricalStringInputViaSimpleRule() throws Exception {
        try (PmmlEnv env = PmmlEnv.create();
             PmmlSession s = PmmlSession.fromFile(env, findModel("SimpleRuleTest.pmml"))) {
            assertTrue(s.getInputNames().contains("BP"));
            Map<String, Object> in = new LinkedHashMap<>();
            in.put("BP", "HIGH");
            in.put("K", 0.05);
            in.put("Age", 40.0);
            in.put("Na", 0.5);
            in.put("Cholesterol", "HIGH");
            assertEquals("drugB", s.run(in).get("predictedValue"));
        }
    }

    @Test public void categoricalStringInputViaClassificationOutput() throws Exception {
        // flag is a boolean categorical field discriminated by the String
        // values "true"/"false" (true -> 1, false -> 0 in this fixture).
        try (PmmlEnv env = PmmlEnv.create();
             PmmlSession s = PmmlSession.fromFile(env, findModel("ClassificationOutputTest.pmml"))) {
            assertEquals(Double.valueOf(1.0), s.run(Map.of("flag", "true")).get("predictedValue"));
            assertEquals(Double.valueOf(0.0), s.run(Map.of("flag", "false")).get("predictedValue"));
        }
    }

    @Test public void valueConversionsStringBooleanNull() throws Exception {
        try (PmmlEnv env = PmmlEnv.create();
             PmmlSession iris = PmmlSession.fromFile(env, findModel("DecisionTreeIris.pmml"))) {
            // String numerics go through string_to_value.
            Map<String, Object> strings = new LinkedHashMap<>();
            strings.put("Petal.Length", "1.4");
            strings.put("Petal.Width", "0.2");
            assertEquals("setosa", iris.run(strings).get("predictedValue"));

            // Boolean -> Continuous 1.0 for the (continuous) length field.
            Map<String, Object> booleans = new LinkedHashMap<>();
            booleans.put("Petal.Length", Boolean.TRUE);
            booleans.put("Petal.Width", 0.2);
            assertEquals("setosa", iris.run(booleans).get("predictedValue"));
        }
        // null -> Missing: scoring must not throw and must produce the key.
        try (PmmlEnv env = PmmlEnv.create();
             PmmlSession gb = PmmlSession.fromFile(env, findModel("GradientBoosterTest.pmml"))) {
            Map<String, Object> in = new LinkedHashMap<>();
            in.put("x", null);
            assertTrue(gb.run(in).containsKey("predictedValue"));
        }
    }

    @Test public void fromBytesEqualsFromFile() throws Exception {
        try (PmmlEnv env = PmmlEnv.create()) {
            Path model = Path.of(findModel("DecisionTreeIris.pmml"));
            byte[] bytes = Files.readAllBytes(model);
            Map<String, Object> expected;
            try (PmmlSession fromFile = PmmlSession.fromFile(env, model.toString())) {
                expected = fromFile.run(irisInput());
            }
            try (PmmlSession fromBytes = PmmlSession.fromBytes(env, bytes)) {
                assertEquals(expected, fromBytes.run(irisInput()));
            }
            // Overload with options.
            PmmlSessionOptions opts = new PmmlSessionOptions()
                .setGraphLevel(PmmlSessionOptions.GraphLevel.ENABLE_BASIC);
            try (PmmlSession fromBytesOpts = PmmlSession.fromBytes(env, bytes, opts)) {
                assertEquals(expected, fromBytesOpts.run(irisInput()));
            }
        }
    }

    @Test public void fromFileWithOptions() throws Exception {
        try (PmmlEnv env = PmmlEnv.create()) {
            PmmlSessionOptions opts = new PmmlSessionOptions()
                .setGraphLevel(PmmlSessionOptions.GraphLevel.ENABLE_EXTENDED)
                .setIntraOpNumThreads(2)
                .setInterOpNumThreads(1)
                .setProviders(List.of("CPU"))
                .addConfigEntry("example.key", "example.value");
            try (PmmlSession s = PmmlSession.fromFile(env, findModel("DecisionTreeIris.pmml"), opts)) {
                assertEquals("setosa", s.run(irisInput()).get("predictedValue"));
            }
        }
    }

    @Test public void unknownProviderThrows() throws Exception {
        try (PmmlEnv env = PmmlEnv.create()) {
            PmmlSessionOptions opts = new PmmlSessionOptions();
            opts.providers = List.of("GPU");
            PmmlException thrown = assertThrows(PmmlException.class,
                () -> PmmlSession.fromFile(env, findModel("DecisionTreeIris.pmml"), opts));
            assertEquals(PmmlException.ErrorCode.INVALID_ARGUMENT, thrown.errorCode);
            assertEquals(1, thrown.code);
        }
    }

    @Test public void outputNamesFilterAndRunOptions() throws Exception {
        try (PmmlEnv env = PmmlEnv.create();
             PmmlSession s = PmmlSession.fromFile(env, findModel("DecisionTreeIris.pmml"))) {
            Map<String, Object> filtered = s.run(irisInput(), List.of("predictedValue"));
            assertEquals(Map.of("predictedValue", "setosa"), filtered);

            PmmlRunOptions options = new PmmlRunOptions()
                .setTag("iris-smoke")
                .setLogLevel(PmmlRunOptions.LogLevel.INFO);
            assertEquals("setosa", s.run(irisInput(), options).get("predictedValue"));

            // Alias spelling (RunOptions extends PmmlRunOptions).
            RunOptions alias = new RunOptions("iris-smoke", "WARNING");
            assertEquals("setosa", s.run(irisInput(), alias).get("predictedValue"));

            Map<String, Object> both = s.run(irisInput(), List.of("predictedValue"), options);
            assertEquals(Map.of("predictedValue", "setosa"), both);
        }
    }

    @Test public void ioBindingRun() throws Exception {
        try (PmmlEnv env = PmmlEnv.create();
             PmmlSession s = PmmlSession.fromFile(env, findModel("DecisionTreeIris.pmml"))) {
            IoBinding binding = new IoBinding()
                .bindInput("Petal.Length", 6.0)
                .bindInput("Petal.Width", 2.0)
                .bindOutput("predictedValue");
            Map<String, Object> out = s.runWithIoBinding(binding);
            assertEquals("virginica", out.get("predictedValue"));
            assertEquals(1, out.size());
            assertEquals(out, binding.getOutputs());
            assertEquals("virginica", binding.getOutputs().get("predictedValue"));
        }
    }

    @Test public void envLifecycleAndClosedHandles() throws Exception {
        PmmlEnv env = PmmlEnv.create();
        PmmlSession session = PmmlSession.fromFile(env, findModel("DecisionTreeIris.pmml"));
        env.close();
        // Sessions hold their own clone of the Rust env: still usable.
        assertEquals("setosa", session.run(irisInput()).get("predictedValue"));
        session.close();

        PmmlException closedEnv = assertThrows(PmmlException.class,
            () -> PmmlSession.fromFile(env, findModel("DecisionTreeIris.pmml")));
        assertEquals(PmmlException.ErrorCode.INVALID_ARGUMENT, closedEnv.errorCode);

        PmmlException closedSession = assertThrows(PmmlException.class,
            () -> session.run(irisInput()));
        assertEquals(PmmlException.ErrorCode.INVALID_ARGUMENT, closedSession.errorCode);
    }

    @Test public void exceptionCodeMapping() throws Exception {
        assertEquals(PmmlException.ErrorCode.INVALID_ARGUMENT,
            new PmmlException(1, "x").errorCode);
        assertEquals(PmmlException.ErrorCode.UNKNOWN,
            new PmmlException(-1, "x").errorCode);
        PmmlException io = new PmmlException(PmmlException.ErrorCode.IO, "x");
        assertEquals(2, io.code);
        assertEquals(PmmlErrorCode.IO, io.getPmmlErrorCode());

        try (PmmlEnv env = PmmlEnv.create()) {
            PmmlException missing = assertThrows(PmmlException.class,
                () -> PmmlSession.fromFile(env, "bench/pmml/NoSuchModel.pmml"));
            assertEquals(PmmlException.ErrorCode.IO, missing.errorCode);
            assertEquals(2, missing.code);
        }
    }
}
