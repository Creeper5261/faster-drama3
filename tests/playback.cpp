#include "../src/playback.hpp"
#include <cmath>

int main() {
    fd3::Playback clock;
    if (clock.target(2000,1,0)!=1) return 1;
    clock.deliver(2000,2048);
    // The first PCM starts the clock. A slower sink cannot reset it.
    if (std::abs(clock.credit(2100)-146.43991)>.01) return 2;
    if (clock.target(2220,1,0)!=1) return 3;
    clock.deliver(2350,2048);
    if (clock.credit(2350)>=0 || clock.target(2350,4,0)>4) return 4;
    for (int i=1;i<80;++i) {
        clock.deliver(2350+i*23,2048);
        clock.target(2350+i*23,1,0);
    }
    if (clock.target(2350+80*23,1,0)!=8) return 5;
    if (clock.target(8000,7,8)>7) return 6;
    return 0;
}
