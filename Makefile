CARGO ?= cargo
BUILD_PROFILE ?= release
HOST_ARCH := $(shell uname -m)
HOST_OS := $(shell if [ -r /etc/os-release ]; then . /etc/os-release; printf '%s%s' "$$ID" "$$VERSION_ID"; else uname -s; fi)
RECO_CACHE_ROOT ?= $(if $(XDG_CACHE_HOME),$(XDG_CACHE_HOME),$(HOME)/.cache)
FFMPEG_RECIPE_REVISION ?= 1
FFMPEG_PREFIX ?= $(RECO_CACHE_ROOT)/reco/ffmpeg-$(HOST_OS)-$(HOST_ARCH)-r$(FFMPEG_RECIPE_REVISION)

# Cargo commands that compile run through the launcher `make deps` leaves in
# FFMPEG_PREFIX. It points pkg-config at stock FFmpeg development files on a
# host whose own cannot build the bindings (NVIDIA's Jetson FFmpeg) and changes
# nothing anywhere else. scripts/setup_ffmpeg.sh has the details.
CARGO_RUN := "$(FFMPEG_PREFIX)/run" $(CARGO)

# Debug links bound the memory a build needs: reco-gui's takes about 4 GB of
# RAM with its rustc, the others 1-2 GB each, and Cargo's default of one job
# per CPU runs that many at once. On a host that cannot hold them the kernel
# kills desktop processes before it kills a linker. So where one job per CPU
# does not fit, the default is one job per 2 GiB of RAM beyond the first 4 GiB,
# and at least one.
LOW_MEMORY_JOBS := $(shell awk -v cpus="$$(getconf _NPROCESSORS_ONLN 2>/dev/null)" \
	'/^MemTotal:/ { jobs = int(($$2 - 4194304) / 2097152); if (jobs < 1) jobs = 1; if (cpus > jobs) print jobs }' \
	/proc/meminfo 2>/dev/null)

# Forward `make -j N` to Cargo as -j N. GNU make normalizes -jN/-j N/--jobs=N
# into a single "-jN" word in MAKEFLAGS; a bare "-j" asks for Cargo's default of
# one job per CPU. Override directly with `make CARGO_JOBS=4 ...`.
# These stay deferred (=): before GNU make 4.4, MAKEFLAGS has no -j while the
# makefile is being read, only once a recipe runs.
MAKE_JOBS_FLAG = $(firstword $(filter -j%,$(MAKEFLAGS)))
CARGO_JOBS ?= $(if $(MAKE_JOBS_FLAG),$(patsubst -j%,%,$(MAKE_JOBS_FLAG)),$(LOW_MEMORY_JOBS))
CARGO_JOBS_FLAG = $(if $(strip $(CARGO_JOBS)),-j $(strip $(CARGO_JOBS)),)
# `make cargo` gets the same count through the environment, since its arguments
# need not be a command that takes -j. A -j among them still wins.
CARGO_JOBS_ENV = $(if $(strip $(CARGO_JOBS)),CARGO_BUILD_JOBS=$(strip $(CARGO_JOBS)),)

all: print_targets

# Each Cargo command parallelizes itself and they all share target/, so make
# runs one at a time whatever -j says.
.NOTPARALLEL:

.PHONY: all print_targets deps build release check \
	reco-cli reco-gui reco-obs run-info run-gui cargo \
	test clippy clippy-profiling fmt fmt-check lint ci doc clean

deps:
	scripts/setup_ffmpeg.sh --ensure "$(FFMPEG_PREFIX)"

build: deps
	$(CARGO_RUN) build --workspace $(CARGO_JOBS_FLAG)

release: deps
	$(CARGO_RUN) build --workspace --release $(CARGO_JOBS_FLAG)

check: deps
	$(CARGO_RUN) check --workspace $(CARGO_JOBS_FLAG)

reco-cli: deps
	$(CARGO_RUN) build --profile $(BUILD_PROFILE) -p reco-cli $(CARGO_JOBS_FLAG)

reco-gui: deps
	$(CARGO_RUN) build --profile $(BUILD_PROFILE) -p reco-gui $(CARGO_JOBS_FLAG)

reco-obs: deps
	$(CARGO_RUN) build --profile $(BUILD_PROFILE) -p reco-obs $(CARGO_JOBS_FLAG)

run-info: deps
	$(CARGO_RUN) run --profile $(BUILD_PROFILE) -p reco-cli $(CARGO_JOBS_FLAG) -- info

run-gui: deps
	$(CARGO_RUN) run --profile $(BUILD_PROFILE) -p reco-gui $(CARGO_JOBS_FLAG)

cargo: deps
	$(CARGO_JOBS_ENV) $(CARGO_RUN) $(ARGS)

test: deps
	$(CARGO_RUN) test --workspace $(CARGO_JOBS_FLAG)

clippy: deps
	$(CARGO_RUN) clippy --workspace --all-targets $(CARGO_JOBS_FLAG) -- -D warnings

clippy-profiling: deps
	$(CARGO_RUN) clippy --workspace --all-targets --features profiling $(CARGO_JOBS_FLAG) -- -D warnings

fmt:
	$(CARGO) fmt --all

fmt-check:
	$(CARGO) fmt --all -- --check

lint: fmt-check clippy clippy-profiling

ci: lint test

doc: deps
	$(CARGO_RUN) doc --workspace --no-deps $(CARGO_JOBS_FLAG)

clean:
	$(CARGO) clean

print_targets:
	@printf '%s\n' \
		"Available make targets (run 'make <target>'):" \
		'' \
		"'make -j N <target>' forwards N to Cargo as -j N; override directly with CARGO_JOBS=N." \
		'Without either, Cargo runs one job per CPU$(if $(LOW_MEMORY_JOBS),; this host is short of RAM for that and defaults to -j $(LOW_MEMORY_JOBS),).' \
		'System packages (FFmpeg, pkg-config, clang, libobs-dev) are listed in README.md' \
		'and .github/workflows/rust.yml.' \
		'' \
		'Dependencies' \
		'------------' \
		'deps              Ensure FFmpeg development files the Rust bindings can build against.' \
		'                  Uses the system ones where they work. On NVIDIA Jetson FFmpeg it unpacks' \
		'                  the stock distribution -dev packages into $(FFMPEG_PREFIX)' \
		'                  and leaves the installed FFmpeg alone. Every target that compiles runs it.' \
		'' \
		'Build Outputs' \
		'-------------' \
		'build             Build every crate (cargo build --workspace).' \
		'release           Build every crate with --release.' \
		'check             Type-check every crate (cargo check --workspace).' \
		'' \
		'Apps' \
		'----' \
		'reco-cli          Build the reco CLI (BUILD_PROFILE=$(BUILD_PROFILE); use BUILD_PROFILE=dev for a debug build).' \
		'reco-gui          Build the desktop GUI.' \
		'reco-obs          Build the OBS Studio plugin.' \
		'run-info          Run reco info: GPU and encoder report (smoke check).' \
		'run-gui           Run the desktop GUI.' \
		"cargo             Run any Cargo command the same way: make cargo ARGS='test -p reco-io'." \
		'' \
		'Tests & Checks' \
		'--------------' \
		'test              cargo test --workspace.' \
		'clippy            Clippy on all targets with -D warnings.' \
		'clippy-profiling  The same with --features profiling.' \
		'fmt               Format the workspace.' \
		'fmt-check         Check formatting without changing files.' \
		'lint              fmt-check, clippy and clippy-profiling.' \
		'ci                lint and test: what a pull request must pass.' \
		'doc               Build the API documentation (cargo doc --workspace --no-deps).' \
		'' \
		'Maintenance & Cleanup' \
		'---------------------' \
		'clean             cargo clean.' \
		'' \
		'Meta' \
		'----' \
		'print_targets     Shows this help text.'
