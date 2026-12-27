// Compiled only by fd3-pair-lab, inside namespace fd3. No runtime policy
// feedback: attempt counts and rejected rows must not affect placement.
void Experts::capture_pair(int layer,int n,const float* logits,const float* inputs,
                           cudaStream_t stream,const Byte* next,int bytes) {
    auto& h=*impl_;
    if (!h.hot || h.feedback) throw std::logic_error("pair lab needs fixed hot slots");
    float* mid=h.work.get();
    float* out=mid+n*8*512;
    auto* slots=reinterpret_cast<int*>(out+n*8*2048);
    if (n<2 || size_t(n)*8>max_pairs) throw std::logic_error("invalid expert window");
    for (int lane=0; lane<n; ++lane)
        gpu::resident_slots<<<1,32,0,stream>>>(logits+lane*256,h.routes.get()+layer*256,slots+lane*8);
    const auto* bank=h.cache->get(); // resident_slots returns absolute offsets
    project(bank,WindowRows{slots},inputs,mid,out,h.work.get()+prompt_rows,n,n*8,slots,stream);
    publish<<<dim3(4,n*8),128,0,stream>>>(slots,reinterpret_cast<float4*>(out),
                                         reinterpret_cast<float4*>(h.stage.mapped));
    if (bytes>=8192)
        lookahead<<<bytes/8192,256,0,stream>>>(slots,next);
}

void Experts::add_pair(int layer,int n,const float* input,const int* ids,const float* probs,
                       float* residual,cudaStream_t queue,Timing* timing) {
    auto& h=*impl_;
    const auto& b=h.banks[layer];
    if (!h.frozen) throw std::logic_error("uncalibrated pair");
    alignas(64) float outputs[4*8*2048];
    if (n<2 || n>4) throw std::logic_error("invalid expert window");
    auto t=timing ? Clock::now() : Clock::time_point{};
    host_batch(h.team,b.weights,n,input,ids,probs,residual,outputs,b.slot);
    if (timing) timing->host_ms+=lap(t);
    check(cudaStreamSynchronize(queue));
    if (timing) timing->join_ms+=lap(t);
    auto pinned=reinterpret_cast<const float*>(h.stage.ptr);
    for (int i=0; i<n*8; i+=8) {
        std::array<const float*,8> rows;
        for (int j=0; j<8; ++j) {
            bool device=b.slot[ids[i+j]]>=0;
            rows[j]=(device ? pinned : outputs)+(i+j)*2048;
            if (timing && device) ++timing->hits;
        }
        merge(rows,probs+i,residual+(i/8)*2048);
    }
}
