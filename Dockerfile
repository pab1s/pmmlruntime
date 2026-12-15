# Score PMML from a mounted file or CSV with no JVM in the image.
#
#   docker build -t pmmlruntime:0.1 .
#   docker run --rm -v "$PWD:/data" pmmlruntime:0.1 score model.pmml input.csv --output out.csv
#   docker run --rm -v "$PWD:/data" pmmlruntime:0.1 score model.pmml - --format jsonl < input.jsonl
#   docker run --rm -v "$PWD:/data" pmmlruntime:0.1 info model.pmml
#   docker run --rm -v "$PWD:/data" pmmlruntime:0.1 validate model.pmml
#
# The runtime stage carries one binary and no toolchain, no JDK, and no Python.

FROM rust:1.85-bookworm AS builder
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
RUN cargo build -p pmmlruntime --release --bin pmmlruntime

FROM gcr.io/distroless/cc-debian12
COPY --from=builder /src/target/release/pmmlruntime /usr/local/bin/pmmlruntime
WORKDIR /data
ENTRYPOINT ["/usr/local/bin/pmmlruntime"]
