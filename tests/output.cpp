#include "new_output.hpp"
#include <barrier>
#include <chrono>
#include <future>
#include <string>

int main() {
    auto id=std::chrono::steady_clock::now().time_since_epoch().count();
    auto path=std::filesystem::temp_directory_path()/("fd3-output-"+std::to_string(id));
    std::barrier start(2);
    auto write=[&](char marker) {
        start.arrive_and_wait();
        std::ofstream file;
        try {
            fd3::create_output(file,path);
        } catch (const std::runtime_error&) { return false; }
        file<<std::string(4096,marker);
        file.close();
        return file.good();
    };
    auto peer=std::async(std::launch::async,write,'b');
    bool a=write('a'), b=peer.get();
    if (a==b) return 1;
    std::string text;
    std::ifstream(path)>>text;
    std::filesystem::remove(path);
    return text!=std::string(4096,a?'a':'b');
}
