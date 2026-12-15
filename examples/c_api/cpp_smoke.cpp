// cpp_smoke.cpp — C++ smoke for pmml_runtime.hpp (Api v2 RAII wrapper).
//
// Scores one Iris row (Petal.Length=1.4, Petal.Width=0.2) and prints
// predictedValue ("setosa"). Build against the cargo-built library:
//
//   c++ -Iinclude examples/c_api/cpp_smoke.cpp -Ltarget/debug -lpmmlruntime
//       -Wl,-rpath,$PWD/target/debug -o /tmp/cpp_smoke
//   /tmp/cpp_smoke bench/pmml/DecisionTreeIris.pmml

#include "pmml_runtime.hpp"

#include <iostream>
#include <string>
#include <unordered_map>

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "bench/pmml/DecisionTreeIris.pmml";
    try {
        pmml::Env env{PMML_LOG_WARNING, "cpp_smoke"};
        pmml::SessionOptions opts;
        opts.SetGraphOptimizationLevel(PMML_GRAPH_ENABLE_BASIC);
        pmml::Session sess{env, path, opts};

        std::unordered_map<std::string, PmmlValue> inputs{
            {"Petal.Length", pmml::Value::Continuous(1.4).get()},
            {"Petal.Width", pmml::Value::Continuous(0.2).get()},
        };
        auto out = sess.Run(inputs);
        auto it = out.find("predictedValue");
        if (it == out.end()) {
            std::cerr << "predictedValue missing from Run output\n";
            return 1;
        }
        pmml::Value predicted{it->second};
        std::cout << "predictedValue=" << predicted.as_string(sess) << "\n";
    } catch (const pmml::Exception& e) {
        std::cerr << "pmml error [" << static_cast<int>(e.code) << "]: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
