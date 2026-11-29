CXX = mpic++
HEAT_FLAGS = -std=c++17 -O2 -ffp-contract=off

.PHONY: all clean
all: heat

heat: main.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(HEAT_FLAGS) main.cpp -o $@ $(LDFLAGS) $(LDLIBS)

heat-unstable: main.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(HEAT_FLAGS) -DHEAT_INSTABILITY_DEMO main.cpp -o $@ $(LDFLAGS) $(LDLIBS)

clean:
	$(RM) heat heat-unstable
