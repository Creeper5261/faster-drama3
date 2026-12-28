#include "dac.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <numeric>
#include <stdexcept>

namespace fd3 {
namespace {
using std::string;
using std::to_string;
constexpr size_t width = 1024;
constexpr size_t hop = 2048;
void require(bool valid, const string& key) {
    if (!valid) throw std::runtime_error("Invalid reference encoder tensor: " + key);
}

// Multiple time steps share a projection. Per-worker scratch holds only
// one stripe of the matrix, independent of the length of the recording.
Vec project(const Tensor& matrix, const Vec& x, size_t in, size_t out) {
    require(matrix.shape == std::vector<size_t>{out, in} && x.size()%in == 0 && out%16==0,
            "linear");
    auto w = matrix.values();
    size_t n = x.size()/in;
    Vec y(n*out);
    constexpr size_t tile = 16;
    #pragma omp parallel
    {
        Vec stripe(in*tile);
        #pragma omp for schedule(static)
        for (std::ptrdiff_t block=0; block<std::ptrdiff_t(out/tile); ++block) {
            const auto o=size_t(block)*tile;
            for (size_t k=0; k<in; ++k)
                for (size_t j=0; j<tile; ++j) stripe[k*tile+j]=w[(o+j)*in+k];
            for (size_t i=0; i<n; i+=4) {
                alignas(64) float s[4][tile]{};
                const auto* a=x.data()+i*in;
                const auto* b=stripe.data();
                if (i+4<=n) {
                    for (size_t k=0; k<in; ++k, b+=tile) {
                        for (size_t j=0; j<tile; ++j) {
                            s[0][j]+=a[k]*b[j];
                            s[1][j]+=a[k+in]*b[j];
                            s[2][j]+=a[k+2*in]*b[j];
                            s[3][j]+=a[k+3*in]*b[j];
                        }
                    }
                } else {
                    for (size_t r=0; i+r<n; ++r)
                        for (size_t k=0; k<in; ++k)
                            for (size_t j=0; j<tile; ++j)
                                s[r][j]+=a[k+r*in]*b[k*tile+j];
                }
                for (size_t r=0; r<4 && i+r<n; ++r)
                    std::copy_n(s[r],tile,y.data()+(i+r)*out+o);
            }
        }
    }
    return y;
}

Vec rms(const Vec& x, const Tensor& norm) {
    const auto gain=norm.values();
    require(gain.size()==width && x.size()%width==0,"rms norm");
    Vec y(x.size());
    for (size_t i=0; i<x.size(); i+=width) {
        auto* row=x.data()+i;
        float power=std::inner_product(row,row+width,row,0.f)/width;
        float scale=1.f/std::sqrt(power+1e-5f);
        for (size_t j=0; j<width; ++j) y[i+j]=(row[j]*scale)*gain[j];
    }
    return y;
}

void unit(float* v) {
    float scale=1.f/std::max(1e-12f,std::sqrt(std::inner_product(v,v+8,v,0.f)));
    for (size_t i=0; i<8; ++i) v[i]*=scale;
}
}

void Dac::encode_transformer(Vec& x, const string& name, size_t layers, size_t window) {
    // The upstream codec precomputes these pairs at BF16 precision even
    // with FP32 activations. Recomputing exact trig can flip RVQ decisions.
    auto rotary=weight(name+".freqs_cis").values();
    require(rotary.size()>=x.size()/width*64, name+".freqs_cis");
    for (size_t l=0; l<layers; ++l) {
        string p=name+".layers."+to_string(l)+".";
        auto add=[&](const string& key, const Vec& y) {
            const auto gamma=weight(p+key+"_layer_scale.gamma").values();
            require(gamma.size()==width && y.size()==x.size(),p);
            for (size_t i=0; i<x.size(); ++i) x[i]+=y[i]*gamma[i%width];
        };
        Vec z=rms(x,weight(p+"attention_norm.weight"));
        auto qkv=project(weight(p+"attention.wqkv.weight"),z,width,3*width);
        Attention attention;
        for (size_t i=0; i<x.size(); i+=width) {
            const auto* q=qkv.data()+3*i;
            auto row=attention.step(Vec(q,q+3*width),window,{rotary.data()+i/width*64,64});
            std::copy(row.begin(),row.end(),z.data()+i);
        }
        add("attention",project(weight(p+"attention.wo.weight"),z,width,width));
        z=rms(x,weight(p+"ffn_norm.weight"));
        auto gate=project(weight(p+"feed_forward.w1.weight"),z,width,3*width);
        auto up=project(weight(p+"feed_forward.w3.weight"),z,width,3*width);
        #pragma omp parallel for schedule(static)
        for (std::ptrdiff_t index=0; index<std::ssize(gate); ++index) {
            const auto i=size_t(index);
            gate[i]*=up[i]/(1.f+std::exp(-gate[i]));
        }
        add("ffn",project(weight(p+"feed_forward.w2.weight"),gate,3*width,width));
    }
    x=rms(x,weight(name+".norm.weight"));
}

// Lookup uses normalized vectors. The residual must subtract the projection
// of the original, unnormalized code, including its output bias.
std::vector<Codes> Dac::quantize(Vec& x) const {
    std::vector<Codes> codes(x.size()/width);
    for (size_t b=0; b<10; ++b) {
        string p=b ? "quantizer.quantizer.quantizers."+to_string(b-1)
                   : "quantizer.semantic_quantizer.quantizers.0";
        auto in=weight(p+".in_proj.weight").values(), ib=weight(p+".in_proj.bias").values();
        auto out=weight(p+".out_proj.weight").values(), ob=weight(p+".out_proj.bias").values();
        auto raw=weight(p+".codebook.weight").values();
        size_t n=b ? 1024 : 4096;
        require(raw.size()==n*8 && in.size()==width*8 && out.size()==width*8 &&
                ib.size()==8 && ob.size()==width,p);
        Vec table=raw;
        for (size_t j=0; j<n; ++j) unit(table.data()+8*j);
        #pragma omp parallel for schedule(static)
        for (std::ptrdiff_t row=0; row<std::ssize(codes); ++row) {
            const auto t=size_t(row);
            auto* v=x.data()+t*width;
            float query[8];
            for (size_t i=0; i<8; ++i)
                query[i]=std::inner_product(v,v+width,in.data()+width*i,0.f)+ib[i];
            unit(query);
            float best=-2.f;
            int choice=0;
            for (size_t j=0; j<n; ++j) {
                float score=std::inner_product(query,query+8,table.data()+8*j,0.f);
                if (score>best) { best=score; choice=int(j); }
            }
            codes[t][b]=choice;
            const auto* value=raw.data()+8*choice;
            for (size_t i=0; i<width; ++i)
                v[i]-=std::inner_product(value,value+8,out.data()+8*i,0.f)+ob[i];
        }
    }
    return codes;
}

std::vector<Codes> Dac::encode(const Model& model, std::span<const float> samples) {
    if (samples.empty() || samples.size()>4096*hop)
        throw std::invalid_argument("expected 1..4096 reference frames");
    Dac net(model);
    const size_t frames=(samples.size()+hop-1)/hop;
    Vec latent;
    latent.reserve(frames*4*width);
    // Keep only the receptive field between waveform tiles. Hop-aligned
    // boundaries need no interior padding, even through four decimations.
    constexpr size_t block=16*hop;
    for (size_t start=0; start<samples.size(); start+=block) {
        auto part=samples.subspan(start,std::min(block,samples.size()-start));
        Vec x(part.begin(),part.end());
        x.resize((x.size()+hop-1)/hop*hop);
        x=net.convolve(x,"encoder.block.0",1);
        size_t channels=64, stage=0;
        for (size_t stride : {2,4,8,8}) {
            string p="encoder.block."+to_string(++stage)+".block.";
            int r=0;
            for (size_t dilation : {1,3,9}) {
                string q=p+to_string(r++)+".block.";
                Vec z=x;
                net.snake(z,q+"0");
                z=net.convolve(z,q+"1",channels,dilation);
                net.snake(z,q+"2");
                z=net.convolve(z,q+"3",channels);
                require(z.size()==x.size(),q);
                for (size_t j=0; j<x.size(); ++j) x[j]+=z[j];
            }
            net.snake(x,p+"3");
            x=net.convolve(x,p+"4",channels,1,1,stride);
            channels*=2;
        }
        latent.insert(latent.end(),x.begin(),x.end());
    }
    net.filters_.clear();
    require(latent.size()==frames*4*width,"encoder");
    net.encode_transformer(latent,"encoder.block.4.block.5",4,512);
    net.snake(latent,"encoder.block.5");
    latent=net.convolve(latent,"encoder.block.6",width);
    for (int i=0; i<2; ++i) {
        string p="quantizer.downsample."+to_string(i);
        latent=net.convolve(latent,p+".0",width,1,1,2);
        net.convnext(latent,p+".1");
    }
    require(latent.size()==frames*width,"quantizer");
    net.encode_transformer(latent,"quantizer.pre_module",8,128);
    return net.quantize(latent);
}
} // namespace fd3
