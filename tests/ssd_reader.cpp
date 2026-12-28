#include "ssd_reader.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <memory>
#include <thread>
#ifdef _WIN32
#include <winioctl.h>
#endif

namespace {
using fd3::SsdReader;
constexpr int bytes=SsdReader::expert_bytes;
struct alignas(4096) Buffer { unsigned char data[bytes]; };

void check(bool result) {
    if (!result) throw std::runtime_error("SSD reader test failed");
}

template<typename Error, class F>
void rejects(F call) {
    try { call(); }
    catch (const Error&) { return; }
    throw std::runtime_error("expected SSD reader error");
}

void fixture(const std::filesystem::path& path) {
#ifdef _WIN32
    HANDLE file=CreateFileW(path.c_str(),GENERIC_READ|GENERIC_WRITE,0,nullptr,CREATE_NEW,0,nullptr);
    check(file!=INVALID_HANDLE_VALUE);
    DWORD returned;
    USHORT mode=COMPRESSION_FORMAT_NONE;
    const bool plain=DeviceIoControl(file,FSCTL_SET_COMPRESSION,&mode,sizeof(mode),nullptr,0,&returned,nullptr);
    const bool sparse=DeviceIoControl(file,FSCTL_SET_SPARSE,nullptr,0,nullptr,0,&returned,nullptr);
    CloseHandle(file);
    check(plain && sparse);
#else
    check(bool(std::ofstream(path,std::ios::binary)));
#endif
    std::fstream output(path,std::ios::in|std::ios::out|std::ios::binary);
    for (int id:{0,255}) {
        output.seekp(id*bytes);
        for (int plane=0;plane<3;++plane) {
            std::string data(bytes/3,char(1+plane+(id ? 3 : 0)));
            output.write(data.data(),data.size());
        }
    }
    output.close();
    check(bool(output));
}

void verify(const Buffer& buf,int id) {
    for (int i=0;i<bytes;++i)
        check(buf.data[i]==1+i/(bytes/3)+(id ? 3 : 0));
}
}

int main(int argc, char** argv) {
    check(argc==1 || argc==2);
    const auto dir=argc==2 ? std::filesystem::path(argv[1]) :
        std::filesystem::current_path()/("ssd-fixture-"+std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    check(std::filesystem::create_directory(dir));
    rejects<std::invalid_argument>([&]{ SsdReader reader(dir,0); });
    fixture(dir/"layer-39.bin");
    auto a=std::make_unique<Buffer>(), b=std::make_unique<Buffer>();
    {
        SsdReader reader(dir,2);
        check(!reader.has(-1) && !reader.has(0) && reader.has(39) && !reader.has(40));
        rejects<std::out_of_range>([&]{ reader.submit(2,39,0,a->data); });
        rejects<std::invalid_argument>([&]{ reader.submit(0,0,0,a->data); });
        rejects<std::invalid_argument>([&]{ reader.submit(0,39,256,a->data); });
        rejects<std::invalid_argument>([&]{ reader.submit(0,39,0,a->data+1); });
        rejects<std::logic_error>([&]{ reader.wait(0); });
        check(!reader.ready(1));
        reader.submit(0,39,255,a->data);
        rejects<std::logic_error>([&]{ reader.submit(0,39,0,b->data); });
        reader.submit(1,39,0,b->data);
        auto until=std::chrono::steady_clock::now()+std::chrono::seconds(5);
        while (!reader.ready(1)) {
            check(std::chrono::steady_clock::now()<until);
            std::this_thread::yield();
        }
        reader.wait(1);
        reader.wait(0);
        verify(*a,255);
        verify(*b,0);
        for (int i=0;i<8;++i) {
            reader.submit(0,39,255,a->data);
            reader.cancel(0);
            check(!reader.ready(0));
            reader.cancel(0);
            reader.submit(0,39,0,a->data);
            reader.wait(0);
            verify(*a,0);
        }
        reader.submit(0,39,255,a->data);
        reader.submit(1,39,0,b->data);
    }
    check(bool(std::ofstream(dir/"layer-00.bin",std::ios::binary)));
    rejects<std::runtime_error>([&]{ SsdReader reader(dir,1); });
    if (argc==1) {
        check(std::filesystem::remove(dir/"layer-00.bin"));
        check(std::filesystem::remove(dir/"layer-39.bin"));
        check(std::filesystem::remove(dir));
    }
}
