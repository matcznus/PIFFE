# Portable C++17 build. All generated executables live in bin/, except dyson.
CXX ?= g++
PYTHON ?= python3
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic
CPPFLAGS += -Iinclude
USE_OPENMP ?= 1
ifeq ($(USE_OPENMP),1)
CPPFLAGS += -fopenmp
LDLIBS += -fopenmp
endif
ifeq ($(USE_BLAS),1)
CPPFLAGS += -DDYSON_USE_BLAS
BLAS_LIBS ?= -lblas
LDLIBS += $(BLAS_LIBS)
endif
HEADERS := $(wildcard include/*.hpp include/detail/*.hpp)
TEST_NAMES := second third parallel hybrid local_quapi manuscript
TESTS := $(addprefix bin/test_,$(TEST_NAMES))
DRIVERS := bin/manuscript_experiment bin/spin_temperature_experiment bin/chain50_experiment
.PHONY: all test check example smoke figures clean sanitize
all: dyson $(DRIVERS)

bin:
	mkdir -p $@

dyson: src/main.cpp $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ $(LDLIBS)

bin/manuscript_experiment: benchmarks/manuscript_experiment.cpp $(HEADERS) | bin
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ $(LDLIBS)

bin/spin_temperature_experiment: benchmarks/spin_temperature_experiment.cpp $(HEADERS) | bin
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ $(LDLIBS)

# These are the caps used for the completed 16-worker Figure 9 calculation.
# max-values is per array, not a bound on total process memory.
bin/chain50_experiment: benchmarks/chain50_hpc_experiment.cpp $(HEADERS) | bin
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -DDYSON_HPC_MAX_THREADS=16 -DDYSON_HPC_MAX_VALUES=700000000ULL $< -o $@ $(LDLIBS)

bin/test_%: tests/test_%.cpp $(HEADERS) | bin
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ $(LDLIBS)

test: $(TESTS)
	@set -e; for test in $(TESTS); do ./$$test; done

check: all test
	$(PYTHON) tests/test_cli.py ./dyson
	$(PYTHON) tests/test_quapi_reference.py
	$(PYTHON) tests/test_manuscript_measurements.py

example: all
	$(PYTHON) benchmarks/run_manuscript_experiments.py examples/spin.json --out output/example --binary bin/manuscript_experiment --jobs 1

smoke: all
	$(PYTHON) scripts/smoke.py

figures:
	$(PYTHON) scripts/reproduce.py

sanitize: | bin
	@set -e; for name in parallel hybrid local_quapi manuscript; do \
	  $(CXX) $(CPPFLAGS) -O1 -g -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer tests/test_$$name.cpp -o bin/sanitize_$$name $(LDLIBS); \
	  ASAN_OPTIONS=detect_leaks=0 ./bin/sanitize_$$name; \
	done

clean:
	rm -rf bin dyson
